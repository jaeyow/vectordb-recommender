"""API routes for the recommendation service."""

from fastapi import APIRouter, HTTPException, Query

from .database import (
    check_database_health,
    get_embedding_stats,
    get_similar_items,
    get_user_recommendations,
)
from .schemas import (
    ErrorResponse,
    HealthResponse,
    RecommendationItem,
    SimilarItemsResponse,
    StatsResponse,
    UserRecommendationsResponse,
)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health check",
)
async def health_check():
    """
    Check the health of the service.

    Returns the service status and database connection status.
    """
    db_healthy = check_database_health()

    return HealthResponse(
        status="healthy" if db_healthy else "degraded",
        database=db_healthy,
    )


@router.get(
    "/recommendations/user/{user_id}",
    response_model=UserRecommendationsResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Recommendations"],
    summary="Get personalized recommendations for a user",
)
async def get_recommendations_for_user(
    user_id: str,
    limit: int = Query(default=10, ge=1, le=100, description="Number of recommendations"),
):
    """
    Get personalized item recommendations for a specific user.

    Uses the user's embedding to find items with the highest similarity scores.

    - **user_id**: The unique identifier of the user
    - **limit**: Maximum number of recommendations to return (1-100)
    """
    recommendations = get_user_recommendations(user_id, limit)

    if not recommendations:
        raise HTTPException(
            status_code=404,
            detail=f"User '{user_id}' not found or has no recommendations",
        )

    return UserRecommendationsResponse(
        user_id=user_id,
        recommendations=[
            RecommendationItem(item_id=item_id, score=score)
            for item_id, score in recommendations
        ],
        count=len(recommendations),
    )


@router.get(
    "/recommendations/item/{item_id}",
    response_model=SimilarItemsResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Recommendations"],
    summary="Get similar items",
)
async def get_similar_items_for_item(
    item_id: str,
    limit: int = Query(default=10, ge=1, le=100, description="Number of similar items"),
):
    """
    Get items similar to a specific item.

    Uses the item's embedding to find other items with the highest similarity scores.

    - **item_id**: The unique identifier of the item
    - **limit**: Maximum number of similar items to return (1-100)
    """
    similar_items = get_similar_items(item_id, limit)

    if not similar_items:
        raise HTTPException(
            status_code=404,
            detail=f"Item '{item_id}' not found",
        )

    return SimilarItemsResponse(
        item_id=item_id,
        similar_items=[
            RecommendationItem(item_id=sim_item_id, score=score)
            for sim_item_id, score in similar_items
        ],
        count=len(similar_items),
    )


@router.get(
    "/stats",
    response_model=StatsResponse,
    tags=["Stats"],
    summary="Get embedding statistics",
)
async def get_stats():
    """
    Get statistics about the stored embeddings.

    Returns the number of user and item embeddings in the database.
    """
    stats = get_embedding_stats()
    return StatsResponse(**stats)
