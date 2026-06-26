from pydantic import BaseModel, Field


class Exercise(BaseModel):
    title: str
    description: str
    difficulty: str  # beginner / intermediate / advanced


class Session(BaseModel):
    number: int = Field(ge=1, le=9)
    title: str
    objective: str
    topics: list[str]
    exercises: list[Exercise]
    estimated_minutes: int = Field(gt=0)


class Phase(BaseModel):
    name: str
    description: str
    session_numbers: list[int]


class LearningPath(BaseModel):
    topic: str
    overview: str
    phases: list[Phase]
    # course is always 9 sessions, no more no less
    sessions: list[Session] = Field(min_length=9, max_length=9)


class GenerateRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
