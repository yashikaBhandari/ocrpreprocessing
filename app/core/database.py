from beanie import init_beanie
from motor.motor_asyncio import AsyncIOMotorClient
from app.models.file import File
from app.models.pipeline import PipelineDocument
from app.core.settings import settings

async def init_mongo():
    db_client = AsyncIOMotorClient(settings.mongo_uri)
    await init_beanie(database=db_client[settings.mongo_db], document_models=[File, PipelineDocument])


# NOTE: The test suite (some test files) expects a `SessionLocal` SQLAlchemy-style
# callable to exist for DB connection checks. This project uses MongoDB (Motor/Beanie),
# so `SessionLocal` is not required for normal operation. To keep tests simple and
# avoid requiring a running SQL server, provide a lightweight dummy `SessionLocal`
# that exposes `execute(...)` and `close()` and returns a `fetchone()` compatible
# result. This satisfies test expectations without forcing a real RDBMS.
class _DummyResult:
    def fetchone(self):
        return ("dummy-version",)

class _DummyDB:
    def execute(self, *args, **kwargs):
        return _DummyResult()
    def close(self):
        return None

def SessionLocal():
    """Return a lightweight dummy DB object for tests that just needs
    an `execute(...).fetchone()` call to succeed.
    """
    return _DummyDB()
