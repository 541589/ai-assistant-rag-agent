
from pydantic import BaseModel, Field, field_validator

from config import MAX_USER_INPUT_CHARS


ID_PATTERN = r"^[A-Za-z0-9_-]+$"


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64, pattern=ID_PATTERN)
    conversation_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=ID_PATTERN,
    )
    message: str = Field(min_length=1, max_length=MAX_USER_INPUT_CHARS)

    @field_validator("message", mode="before")
    @classmethod
    def strip_message(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class ChatResponse(BaseModel):
    request_id: str
    content: str
    memory_updated: bool
