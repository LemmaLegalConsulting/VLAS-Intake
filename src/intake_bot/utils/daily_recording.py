"""Best-effort Daily cloud recording for synthetic test sessions."""

import asyncio
from urllib.parse import urlsplit

import aiohttp
from loguru import logger
from pipecat.transports.daily.transport import DailyTransport


def configure_daily_recording(
    transport: DailyTransport, room_url: str, api_key: str
) -> None:
    # Use the server-side API so the bot's meeting token doesn't need to
    # grant participants permission to record. Each call has its own room.
    room = urlsplit(room_url).path.strip("/")
    if not api_key or not room or not room.replace("-", "").replace("_", "").isalnum():
        logger.warning("Daily recording skipped: missing API key or invalid room")
        return

    lock = asyncio.Lock()
    leaving = False
    requested = False

    async def send(action: str) -> bool:
        url = f"https://api.daily.co/v1/rooms/{room}/recordings/{action}"
        settings = {"type": "cloud-audio-only"} if action == "start" else None
        try:
            async with (
                aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=3)
                ) as session,
                session.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=settings,
                    allow_redirects=False,
                ) as response,
            ):
                if 200 <= response.status < 300:
                    logger.info(
                        "Daily recording {} requested for room {}", action, room
                    )
                    return True
                logger.warning(
                    "Daily recording {} failed: HTTP {}", action, response.status
                )
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            logger.warning("Daily recording {} failed: {}", action, type(exc).__name__)
        return False

    @transport.event_handler("on_first_participant_joined")
    async def start(transport, participant):
        nonlocal requested
        async with lock:
            if not leaving and not requested:
                requested = await send("start")

    @transport.event_handler("on_before_leave")
    async def stop(transport):
        nonlocal leaving
        # A short call can end while Daily is still accepting the start request.
        leaving = True
        async with lock:
            if requested:
                await send("stop")

    @transport.event_handler("on_recording_started")
    async def started(transport, status):
        logger.info("Daily recording started for room {}", room)

    @transport.event_handler("on_recording_error")
    async def error(transport, stream_id, message):
        logger.warning("Daily recording error for room {}: {}", room, message)
