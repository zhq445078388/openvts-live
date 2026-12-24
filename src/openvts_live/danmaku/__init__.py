"""Platform-agnostic danmaku ingestion adapters and priority aggregation scheduler."""

from openvts_live.danmaku.base import (
    AggregatedBatch,
    DanmakuAdapter,
    DanmakuFilterConfig,
    SchedulerConfig,
)
from openvts_live.danmaku.bilibili import (
    BilibiliAdapterConfig,
    BilibiliDanmakuAdapter,
    BilibiliPacket,
    build_open_live_headers,
    decode_bili_packets,
    encode_bili_packet,
    parse_bilibili_command,
)
from openvts_live.danmaku.douyin import (
    DefaultDouyinEventParser,
    DouyinAdapterConfig,
    DouyinDanmakuAdapter,
    DouyinEventParser,
)
from openvts_live.danmaku.scheduler import DanmakuScheduler

__all__ = [
    "AggregatedBatch",
    "BilibiliAdapterConfig",
    "BilibiliDanmakuAdapter",
    "BilibiliPacket",
    "DanmakuAdapter",
    "DanmakuFilterConfig",
    "DanmakuScheduler",
    "DefaultDouyinEventParser",
    "DouyinAdapterConfig",
    "DouyinDanmakuAdapter",
    "DouyinEventParser",
    "SchedulerConfig",
    "build_open_live_headers",
    "decode_bili_packets",
    "encode_bili_packet",
    "parse_bilibili_command",
]
