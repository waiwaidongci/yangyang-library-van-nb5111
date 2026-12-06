"""Input contract for 流动图书车站点便笺分流."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-library-van-nb'
TITLE = '流动图书车站点便笺分流'
METHOD = '多项式朴素贝叶斯分类'
TEAM = '石渚流动图书车两名线路协调员和一名回电员'
WORKFLOW = '车辆返站后收回乡镇停靠点的便笺。旧流程按第一个关键词把便笺分到改站通知、还书交接和大字阅读服务。同一张卡可能混写两个主题，错分到下一趟才发现，回电席位又有限。'
DOWNSTREAM = '向三个交接岗分发建议便笺箱，另按下一趟到站时间、站点轮候与模型不确定性分配有限回电名额。'
RESOURCE = 'mobile-library-stop-slips'
SAMPLE_FILE = 'shizhu-van-stop-slips-W07.json'
MIN_ROWS = 35


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    stop: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    service_minutes: int = Field(ge=0, le=1440)
    schedule_tally: int = Field(ge=0, le=20)
    venue_tally: int = Field(ge=0, le=20)
    return_tally: int = Field(ge=0, le=20)
    barcode_tally: int = Field(ge=0, le=20)
    large_print_tally: int = Field(ge=0, le=20)
    audio_tally: int = Field(ge=0, le=20)
    labeled_route: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    review_confidence: float = Field(0.8, ge=0.5, le=0.95)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
