from pydantic import BaseModel, Field, field_validator
from typing import Optional


class ReviewIn(BaseModel):
    product_id: Optional[int] = Field(default=None, ge=0, le=9007199254740991)
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    color: Optional[str] = None
    review_text: str = Field(min_length=1, max_length=20000)
    seller_answer: Optional[str] = Field(default=None, max_length=20000)

    @field_validator('review_text')
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError('Введите текст отзыва.')
        return value.strip()


class PredictionOut(BaseModel):
    prediction: int
    label: str
    probability_fake: float
    model_version: str | None = None
    model_type: str | None = None


class TrainResponse(BaseModel):
    message: str
    train_size: int
    test_size: int
    metrics: dict
