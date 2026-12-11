"""Offline regressions at the real WebSocket / bot worker lifecycle seam."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import uvicorn
import websockets
from loguru import logger
from pipecat.frames.frames import EndFrame, TextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.daily.transport import DailyParams, DailyTransport

import intake_bot.bot as bot_module
import server
from intake_bot.testing.text_pipeline import ScriptedLLMService


@pytest.fixture
def offline_bot(monkeypatch):
    return _install_offline_bot(monkeypatch)


def _install_offline_bot(monkeypatch):
    state = SimpleNamespace(
        ready=asyncio.Event(),
        draining=asyncio.Event(),
        blocked=asyncio.Event(),
        released=asyncio.Event(),
        unblock=asyncio.Event(),
        worker=None,
        transport=None,
        flow_manager=None,
        services=[],
    )

    class OfflineService(FrameProcessor):
        def __init__(self, **kwargs):
            super().__init__()
            self.cleaned = False
            state.services.append(self)

        async def queue_frame(
            self, frame, direction=FrameDirection.DOWNSTREAM, **kwargs
        ):
            if isinstance(frame, EndFrame):
                state.draining.set()
            await super().queue_frame(frame, direction, **kwargs)

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, TextFrame) and frame.text == "block-provider":
                state.blocked.set()
                try:
                    await state.unblock.wait()
                finally:
                    state.released.set()
            await self.push_frame(frame, direction)

        async def cleanup(self):
            await super().cleanup()
            self.cleaned = True

    for name in (
        "IntakeFluxSTTService",
        "IntakeFluxTTSService",
    ):
        original = getattr(bot_module, name)
        # Keep the real upstream settings validation, replacing only provider I/O.
        replacement = type(name, (OfflineService,), {"Settings": original.Settings})
        monkeypatch.setattr(bot_module, name, replacement)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "offline-test-key")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "offline-bedrock-key")
    for name in (
        "ENABLE_TAIL_RUNNER",
        "ENABLE_TAIL_OBSERVER",
        "ENABLE_WHISKER",
        "ENABLE_TRANSCRIPTS",
        "LOG_TO_FILE",
    ):
        monkeypatch.setenv(name, "false")
    monkeypatch.setattr(
        bot_module, "_build_conversational_llm", lambda: ScriptedLLMService([])
    )
    real_open_classifier = bot_module.open_case_classifier
    monkeypatch.setattr(
        bot_module,
        "open_case_classifier",
        lambda llm, *, stubbed=False: real_open_classifier(llm, stubbed=True),
    )
    monkeypatch.setattr(bot_module, "save_state_to_json", AsyncMock())
    monkeypatch.setattr(
        bot_module,
        "save_intake_legalserver",
        AsyncMock(
            return_value=SimpleNamespace(
                overall=bot_module.LegalServerOverall.SKIPPED, message="offline"
            )
        ),
    )
    monkeypatch.setattr(
        server,
        "node_start",
        lambda: {
            "name": "offline",
            "task_messages": [{"role": "system", "content": "Offline test"}],
            "respond_immediately": False,
        },
    )
    real_run_bot = bot_module.run_bot

    async def run_bot(**kwargs):
        configure = kwargs["configure_transport"]

        async def configure_transport(transport, worker, flow_manager, call_id):
            state.worker = worker
            state.transport = transport
            state.flow_manager = flow_manager
            await configure(transport, worker, flow_manager, call_id)

            @worker.event_handler("on_pipeline_started")
            async def ready(_worker, _frame):
                state.ready.set()

        kwargs["configure_transport"] = configure_transport
        await real_run_bot(**kwargs)

    monkeypatch.setattr(server, "run_bot", run_bot)
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["shutdown", "disconnect", "handler-cancel"])
@pytest.mark.parametrize("blocked", [False, True])
async def test_websocket_session_cleanup(monkeypatch, offline_bot, trigger, blocked):
    await _check_session_cleanup(monkeypatch, offline_bot, trigger, blocked)


@pytest.mark.asyncio
async def test_daily_bot_does_not_register_websocket_session_timeout(
    monkeypatch, offline_bot
):
    runner = SimpleNamespace(add_workers=AsyncMock(), run=AsyncMock())
    monkeypatch.setattr(bot_module, "WorkerRunner", lambda **kwargs: runner)
    transport = DailyTransport(
        "https://example.daily.co/offline", "", "Offline", params=DailyParams()
    )
    warnings = []
    sink = logger.add(warnings.append, level="WARNING")
    try:
        await bot_module.run_bot(transport, "offline-daily", "", False)
    finally:
        logger.remove(sink)

    runner.run.assert_awaited_once()
    assert not any(
        "event handler on_session_timeout not registered" in m for m in warnings
    )


@pytest.mark.asyncio
async def test_websocket_session_timeout_drains_pipeline(monkeypatch, offline_bot):
    await _check_session_cleanup(monkeypatch, offline_bot, "session-timeout", False)
    assert offline_bot.draining.is_set()


@pytest.mark.asyncio
async def test_run_bot_default_disconnect_drains_pipeline(monkeypatch, offline_bot):
    websocket_run_bot = server.run_bot

    async def default_run_bot(**kwargs):
        kwargs.pop("cancel_on_disconnect")
        await websocket_run_bot(**kwargs)

    monkeypatch.setattr(server, "run_bot", default_run_bot)
    await _check_session_cleanup(monkeypatch, offline_bot, "disconnect", False)
    assert offline_bot.draining.is_set()


@pytest.mark.asyncio
async def test_websocket_completion_cleans_pending_flow_initialization(
    monkeypatch, offline_bot
):
    started = asyncio.Event()
    settled = asyncio.Event()

    async def initialize(_self, _node):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            settled.set()

    monkeypatch.setattr(bot_module.StateContextFlowManager, "initialize", initialize)
    await _check_session_cleanup(
        monkeypatch, offline_bot, "completion", False, initialization_started=started
    )
    assert settled.is_set()


@pytest.mark.asyncio
async def test_run_bot_whisker_starts_and_shuts_down_cleanly(monkeypatch, offline_bot):
    import pipecat_whisker

    real_whisker_server = pipecat_whisker.WhiskerServer
    created_servers = []
    created_observers = []

    def ephemeral_whisker_server(*args, **kwargs):
        kwargs.setdefault("port", 0)
        srv = real_whisker_server(*args, **kwargs)
        real_create_observer = srv.create_observer

        def record_observer(worker, *obs_args, **obs_kwargs):
            obs = real_create_observer(worker, *obs_args, **obs_kwargs)
            created_observers.append((worker, obs))
            return obs

        srv.create_observer = record_observer
        created_servers.append(srv)
        return srv

    monkeypatch.setenv("ENABLE_WHISKER", "true")
    monkeypatch.setattr(pipecat_whisker, "WhiskerServer", ephemeral_whisker_server)

    await _check_session_cleanup(monkeypatch, offline_bot, "completion", False)

    assert len(created_servers) == 1
    assert len(created_observers) == 1
    observed_worker, observer = created_observers[0]
    assert observed_worker is offline_bot.worker
    assert isinstance(observer, pipecat_whisker.WhiskerObserver)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["runner", "observer", "both"])
async def test_run_bot_tail_reports_pipeline_lifecycle(monkeypatch, offline_bot, mode):
    import pipecat_tail
    from pipecat_tail.sink import CallbackSink

    real_tail_worker = pipecat_tail.TailWorker
    real_tail_observer = pipecat_tail.TailObserver
    messages = []

    async def record_message(message):
        messages.append(message)

    def headless_tail_worker(worker):
        assert mode != "observer"
        return real_tail_worker(worker, sink=CallbackSink(record_message))

    def headless_tail_observer():
        assert mode == "observer", "Runner mode already attaches a Tail observer"
        return real_tail_observer(sink=CallbackSink(record_message))

    if mode in {"runner", "both"}:
        monkeypatch.setenv("ENABLE_TAIL_RUNNER", "true")
    if mode in {"observer", "both"}:
        monkeypatch.setenv("ENABLE_TAIL_OBSERVER", "true")
    monkeypatch.setattr(pipecat_tail, "TailWorker", headless_tail_worker)
    monkeypatch.setattr(pipecat_tail, "TailObserver", headless_tail_observer)

    await _check_session_cleanup(monkeypatch, offline_bot, "completion", False)

    assert [
        message["type"]
        for message in messages
        if message.get("worker") == offline_bot.worker.name
        and message["type"] in {"tail-pipeline-started", "tail-pipeline-finished"}
    ] == ["tail-pipeline-started", "tail-pipeline-finished"]


class _EndFrameDrainBlocked(AssertionError):
    """The upstream push loop cannot consume cancellation during EndFrame drain."""


@pytest.mark.asyncio
@pytest.mark.xfail(
    raises=_EndFrameDrainBlocked,
    strict=True,
    reason="Pipecat 1.11/1.15 cannot process CancelFrame while waiting for an earlier EndFrame; see ws-shutdown-hang ticket",
)
async def test_websocket_shutdown_during_existing_endframe_drain(
    monkeypatch, offline_bot
):
    await _check_session_cleanup(
        monkeypatch, offline_bot, "shutdown", True, draining=True
    )


async def _check_session_cleanup(
    monkeypatch,
    offline_bot,
    trigger,
    blocked,
    draining=False,
    initialization_started=None,
):
    baseline_tasks = asyncio.all_tasks()
    monkeypatch.delenv("WS_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("PIPECAT_ALLOWED_ORIGINS", raising=False)
    app = server.create_app(_env="development")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    config = uvicorn.Config(
        app, log_level="info", ws="websockets-sansio", lifespan="on"
    )
    host = uvicorn.Server(config)
    serving = asyncio.create_task(host.serve(sockets=[sock]))
    client = None
    try:

        async def wait_for_start():
            while not host.started:
                if serving.done():
                    await serving
                    pytest.fail("Uvicorn exited before startup")
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_start(), 2)
        client = await websockets.connect(f"ws://127.0.0.1:{sock.getsockname()[1]}/ws")
        await client.send(json.dumps({"call_id": "offline-shutdown"}))
        await asyncio.wait_for(offline_bot.ready.wait(), 2)
        if initialization_started is not None:
            await asyncio.wait_for(initialization_started.wait(), 2)
        if blocked:
            payload = await ProtobufFrameSerializer().serialize(
                TextFrame("block-provider")
            )
            await client.send(payload)
            await asyncio.wait_for(offline_bot.blocked.wait(), 2)
        if draining:
            await offline_bot.worker.stop_when_done()
            await asyncio.wait_for(offline_bot.draining.wait(), 2)
        if trigger == "completion":
            await offline_bot.worker.stop_when_done()
        elif trigger == "session-timeout":
            await offline_bot.transport._on_session_timeout(None)
        elif trigger == "disconnect":
            await client.close()
        elif trigger == "handler-cancel":
            for task in host.server_state.tasks:
                task.cancel()
        elif trigger in ("SIGINT", "SIGTERM"):
            os.kill(os.getpid(), getattr(signal, trigger))
        else:
            # Uvicorn's signal handler sets this flag. Its shutdown closes all
            # WS connections before waiting for handlers, then exits lifespan.
            host.should_exit = True
        # On client disconnect the listener stays up, but its handler must end.
        handlers = set(host.server_state.tasks)
        if handlers:
            _, pending = await asyncio.wait(handlers, timeout=2)
            if pending and draining:
                raise _EndFrameDrainBlocked(
                    "CancelFrame cannot interrupt existing EndFrame drain"
                )
            assert not pending, (
                "Uvicorn is stuck waiting for the active WebSocket handler"
            )
        host.should_exit = True
        done, _ = await asyncio.wait({serving}, timeout=2)
        assert done, "Uvicorn did not finish graceful shutdown"
        await serving
        if blocked:
            assert offline_bot.released.is_set()
        assert all(service.cleaned for service in offline_bot.services)
        initialization = getattr(offline_bot.flow_manager, "_initialization_task", None)
        assert initialization is None or initialization.done()
        await client.wait_closed()
        await asyncio.sleep(0)
        leaked = asyncio.all_tasks() - baseline_tasks
        assert not leaked, f"Session leaked tasks: {leaked}"
    finally:
        if client is not None:
            await client.close()
        # Release the fake provider on failure so the red baseline also exits.
        offline_bot.unblock.set()
        host.should_exit = True
        await asyncio.wait_for(serving, 5)
        sock.close()


@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM"])
def test_uvicorn_process_exits_on_signal(signal_name):
    result = subprocess.run(
        [sys.executable, "-m", "tests.test_server_shutdown", signal_name],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert "offline-signal-cleanup-ok" in result.stdout, result.stderr
    # Uvicorn deliberately re-raises the captured signal after graceful exit.
    assert result.returncode == -getattr(signal, signal_name), result.stderr


async def _run_signal_child(signal_name):
    from tests.conftest import block_outbound_network

    with pytest.MonkeyPatch.context() as monkeypatch:
        # The subprocess uses the same credential scrubbing and outbound-network
        # guard as pytest, before installing the fake provider adapters.
        network_guard = block_outbound_network.__wrapped__(monkeypatch)
        next(network_guard)
        state = _install_offline_bot(monkeypatch)
        baseline_tasks = asyncio.all_tasks()
        real_server = uvicorn.Server

        class SignalCheckingServer(real_server):
            async def shutdown(self, sockets=None):
                await super().shutdown(sockets=sockets)
                assert state.worker.has_finished()
                assert state.released.is_set()
                assert all(service.cleaned for service in state.services)
                assert state.flow_manager._initialization_task.done()
                assert not (
                    asyncio.all_tasks() - baseline_tasks - {asyncio.current_task()}
                )
                print("offline-signal-cleanup-ok", flush=True)

        monkeypatch.setattr(uvicorn, "Server", SignalCheckingServer)
        try:
            await _check_session_cleanup(monkeypatch, state, signal_name, True)
        finally:
            network_guard.close()


if __name__ == "__main__":
    asyncio.run(_run_signal_child(sys.argv[1]))
