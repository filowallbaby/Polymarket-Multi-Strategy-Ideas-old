"""
Base class for WebSocket clients with heartbeat and auto-reconnect.

Subclasses provide message parsing, the post-connect hook (auth, subscriptions)
and the heartbeat message. Reconnects back off exponentially up to
max_reconnect_delay. Written against websockets v15+.
"""
from __future__ import annotations
import asyncio
import json
import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone 
from enum import Enum, auto
from typing import Any, Callable, Coroutine, Optional

from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, ConnectionClosedOK


logger = logging.getLogger(__name__)

 
class ConnectionState(Enum):
    DISCONNECTED = auto()
    CONNECTING = auto()
    CONNECTED = auto()
    AUTHENTICATED = auto()
    RECONNECTING = auto()


@dataclass
class ConnectionConfig:
    """
    Connection settings. Times are in seconds.

    heartbeat_interval = 0 disables the heartbeat loop. max_connection_lifetime
    > 0 closes and reopens the socket after that long, for servers that drop
    long-lived connections; 0 keeps it open indefinitely.
    """
    url: str
    ping_interval: Optional[float] = 20.0
    ping_timeout: Optional[float] = 20.0
    close_timeout: float = 10.0
    max_connection_lifetime: float = 0
    heartbeat_interval: float = 20.0
    reconnect_delay: float = 5.0
    max_reconnect_delay: float = 60.0


@dataclass
class ConnectionStats:
    """Message counters and UTC timestamps for one connection."""
    connected_at: Optional[datetime] = None
    disconnected_at: Optional[datetime] = None
    reconnect_count: int = 0
    messages_received: int = 0
    messages_sent: int = 0
    last_message_at: Optional[datetime] = None
    last_pong_at: Optional[datetime] = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict, datetimes as ISO 8601 strings."""
        return {
            "connected_at": self.connected_at.isoformat() if self.connected_at else None,
            "disconnected_at": self.disconnected_at.isoformat() if self.disconnected_at else None,
            "reconnect_count": self.reconnect_count,
            "messages_received": self.messages_received,
            "messages_sent": self.messages_sent,
            "last_message_at": self.last_message_at.isoformat() if self.last_message_at else None,
            "last_pong_at": self.last_pong_at.isoformat() if self.last_pong_at else None,
        }


MessageCallback = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


def _get_close_code(exc: ConnectionClosed) -> Optional[int]:
    """Close code sent by the server, or None if we never got a close frame."""
    # websockets v15 keeps the received close frame in exc.rcvd, which may be None
    if hasattr(exc, 'rcvd') and exc.rcvd is not None:
        return exc.rcvd.code
    return None


def _get_close_reason(exc: ConnectionClosed) -> Optional[str]:
    """Same as _get_close_code, for the close reason."""
    if hasattr(exc, 'rcvd') and exc.rcvd is not None:
        return exc.rcvd.reason
    return None


class WebSocketManager(ABC):
    """
    WebSocket connection with a reader task, heartbeat and auto-reconnect.

    Subclasses implement _parse_message, _on_connect, _on_disconnect,
    _do_heartbeat and _emit_message.
    """

    def __init__(self, config: ConnectionConfig, name: str = "WS"):
        self._config = config
        self._name = name

        self._ws = None
        self._state = ConnectionState.DISCONNECTED
        self._stats = ConnectionStats()

        self._message_callbacks: list[MessageCallback] = []  # called for every parsed message
        self._pending_requests: dict[str, asyncio.Future] = {}  # request_id -> future, for send_and_wait

        self._reader_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._reconnect_task: Optional[asyncio.Task] = None
        self._lifetime_task: Optional[asyncio.Task] = None

        self._should_reconnect = True
        # set when we close the socket ourselves at max_connection_lifetime, so
        # the reconnect skips the backoff delay
        self._recycling = False
        self._current_reconnect_delay = config.reconnect_delay

        self.logger = logging.getLogger(f"{__name__}.{name}")

    @property
    def is_connected(self) -> bool:
        return self._state in (ConnectionState.CONNECTED, ConnectionState.AUTHENTICATED)

    @property
    def state(self) -> ConnectionState:
        return self._state

    async def connect(self) -> bool:
        """
        Open the socket and start the reader and heartbeat tasks. False on failure.

        Turns auto-reconnect back on if an earlier disconnect() switched it off.
        """
        if self.is_connected:
            return True

        self._should_reconnect = True
        await self._set_state(ConnectionState.CONNECTING)

        try:
            self._ws = await websocket_connect(
                self._config.url,
                ping_interval=self._config.ping_interval,
                ping_timeout=self._config.ping_timeout,
                close_timeout=self._config.close_timeout,
            )

            await self._set_state(ConnectionState.CONNECTED)
            self._stats.connected_at = self._now()
            # reset the backoff once we're back
            self._current_reconnect_delay = self._config.reconnect_delay

            # leftovers from the previous connection would keep running
            # against this one
            for task in (self._heartbeat_task, self._lifetime_task):
                if task and not task.done():
                    task.cancel()

            self._reader_task = asyncio.create_task(self._reader_loop())

            if self._config.heartbeat_interval > 0:
                self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

            if self._config.max_connection_lifetime > 0:
                self._lifetime_task = asyncio.create_task(self._lifetime_loop())

            # subclass hook, e.g. authenticate and subscribe
            await self._on_connect()

            return True

        except Exception as e:
            self.logger.error(f"Connection failed: {e}")
            await self._set_state(ConnectionState.DISCONNECTED)
            return False

    async def disconnect(self) -> None:
        """Stop all tasks and close the socket. Turns off auto-reconnect."""
        # Clear this before cancelling the reader: a cancelled reader loop still
        # falls through to its reconnect check
        self._should_reconnect = False
        self._recycling = False

        for task in (self._reader_task, self._heartbeat_task, self._reconnect_task, self._lifetime_task):
            await self._cancel_task(task)

        if self._ws:
            try:
                await self._ws.close()
            except Exception as e:
                self.logger.debug(f"Error closing WebSocket: {e}")
            self._ws = None

        await self._set_state(ConnectionState.DISCONNECTED)
        self._stats.disconnected_at = self._now()

        await self._on_disconnect()

    async def send(self, data: dict[str, Any]) -> bool:
        """Send data as JSON. False if we're not connected or the send fails."""
        if not self._ws or not self.is_connected:
            return False

        try:
            await self._ws.send(json.dumps(data))
            self._stats.messages_sent += 1
            return True
        except ConnectionClosed as e:
            code = _get_close_code(e)
            reason = _get_close_reason(e)
            self.logger.warning(f"Send failed - connection closed: code={code}, reason={reason}")
            return False
        except Exception as e:
            self.logger.error(f"Send failed: {e}")
            return False

    async def send_and_wait(
        self,
        data: dict[str, Any],
        request_id: str,
        timeout: float = 10.0
    ) -> Optional[dict[str, Any]]:
        """Send data and wait for the reply tagged with request_id. None on send failure or timeout."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        # _emit_message resolves this when the reply comes in
        self._pending_requests[request_id] = future

        if not await self.send(data):
            self._pending_requests.pop(request_id, None)
            return None

        try:
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            self._pending_requests.pop(request_id, None)
            self.logger.warning(f"Request {request_id} timed out after {timeout}s")
            return None

    def add_message_callback(self, callback: MessageCallback) -> None:
        self._message_callbacks.append(callback)

    def remove_message_callback(self, callback: MessageCallback) -> None:
        if callback in self._message_callbacks:
            self._message_callbacks.remove(callback)

    async def _reader_loop(self) -> None:
        """Read and dispatch messages until the socket closes, then reconnect if enabled."""
        try:
            while self._ws and self.is_connected:
                try:
                    raw = await self._ws.recv()

                    # binary frames arrive as bytes, _parse_message expects str
                    if isinstance(raw, (bytes, bytearray, memoryview)):
                        raw = bytes(raw).decode('utf-8')

                    data = self._parse_message(raw)

                    if data:
                        await self._emit_message(data)

                except ConnectionClosedOK:
                    self.logger.info("Connection closed normally")
                    break
                except ConnectionClosedError as e:
                    code = _get_close_code(e)
                    reason = _get_close_reason(e)
                    self.logger.warning(f"Connection closed with error: code={code}, reason={reason}")
                    break
                except ConnectionClosed as e:
                    code = _get_close_code(e)
                    reason = _get_close_reason(e)
                    self.logger.warning(f"Connection closed: code={code}, reason={reason}")
                    break

        except asyncio.CancelledError:
            # cancelled by disconnect()
            pass
        except Exception as e:
            self.logger.error(f"Reader error: {type(e).__name__}: {e}")

        if self._should_reconnect:
            self._reconnect_task = asyncio.create_task(self._reconnect())

    async def _heartbeat_loop(self) -> None:
        """Call _do_heartbeat every heartbeat_interval seconds while connected."""
        try:
            while self.is_connected:
                await asyncio.sleep(self._config.heartbeat_interval)
                # the connection may have dropped while we slept
                if self.is_connected:
                    await self._do_heartbeat()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.error(f"Heartbeat error: {e}")

    async def _lifetime_loop(self) -> None:
        """Close the socket after max_connection_lifetime; the reader loop then reconnects."""
        try:
            await asyncio.sleep(self._config.max_connection_lifetime)
            if not (self._ws and self.is_connected):
                return
            self.logger.info(
                f"Connection open for {self._config.max_connection_lifetime}s, reconnecting"
            )
            self._recycling = True
            await self._ws.close()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.debug(f"Error closing WebSocket at max lifetime: {e}")

    async def _reconnect(self) -> None:
        """
        Keep trying to connect until it works or disconnect() is called.

        The delay doubles after every attempt, up to max_reconnect_delay, and
        goes back to reconnect_delay after a successful connect(). After a
        max_connection_lifetime close the first attempt is immediate.
        """
        while self._should_reconnect:
            await self._set_state(ConnectionState.RECONNECTING)
            self._stats.reconnect_count += 1

            if self._recycling:
                self._recycling = False
            else:
                self.logger.info(
                    f"Reconnecting in {self._current_reconnect_delay}s "
                    f"(attempt #{self._stats.reconnect_count})"
                )

                await asyncio.sleep(self._current_reconnect_delay)

                # disconnect() may have run while we slept
                if not self._should_reconnect:
                    return

                self._current_reconnect_delay = min(
                    self._current_reconnect_delay * 2,
                    self._config.max_reconnect_delay
                )

            if await self.connect():
                return

    async def _cancel_task(self, task: Optional[asyncio.Task]) -> None:
        # A task can't await itself, e.g. disconnect() called from a message
        # callback running in the reader task
        if task is None or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.debug(f"Task ended with error: {e}")

    async def _set_state(self, state: ConnectionState) -> None:
        old_state = self._state
        self._state = state
        self.logger.debug(f"State: {old_state.name} -> {state.name}")

    def _generate_request_id(self) -> str:
        """Short random ID for send_and_wait requests."""
        return str(uuid.uuid4())[:8]

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    @abstractmethod
    def _parse_message(self, raw: str) -> Optional[dict[str, Any]]:
        """Turn a raw text message into a dict. Return None to drop it."""
        pass

    @abstractmethod
    async def _on_connect(self) -> None:
        """Runs right after the socket opens, e.g. to authenticate and subscribe."""
        pass

    @abstractmethod
    async def _on_disconnect(self) -> None:
        """Cleanup after disconnect(), e.g. resetting subscription state."""
        pass

    @abstractmethod
    async def _do_heartbeat(self) -> None:
        """Send the protocol's keep-alive message."""
        pass

    @abstractmethod
    async def _emit_message(self, data: dict[str, Any]) -> None:
        """
        Pass a parsed message to the registered callbacks.

        Implementations must also resolve the matching future in
        _pending_requests, otherwise send_and_wait never gets its reply.
        """
        pass
