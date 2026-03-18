"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    database: bool = Field(..., description="Database connection status")


class RecommendationItem(BaseModel):
    """A single recommendation item."""

    item_id: str = Field(..., description="Item ID")
    score: float = Field(..., description="Recommendation score")


class UserRecommendationsResponse(BaseModel):
    """Response for user recommendations endpoint."""

    user_id: str = Field(..., description="User ID")
    recommendations: list[RecommendationItem] = Field(
        default_factory=list,
        description="List of recommended items",
    )
    count: int = Field(..., description="Number of recommendations returned")


class SimilarItemsResponse(BaseModel):
    """Response for similar items endpoint."""

    item_id: str = Field(..., description="Source item ID")
    similar_items: list[RecommendationItem] = Field(
        default_factory=list,
        description="List of similar items",
    )
    count: int = Field(..., description="Number of similar items returned")


class StatsResponse(BaseModel):
    """Response for stats endpoint."""

    n_users: int = Field(..., description="Number of user embeddings")
    n_items: int = Field(..., description="Number of item embeddings")


class ErrorResponse(BaseModel):
    """Error response."""

    detail: str = Field(..., description="Error message")
