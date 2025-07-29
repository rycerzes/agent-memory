import os
import logging
import threading
from typing import Any, Dict, List, Optional
from sqlalchemy import create_engine, Column, Text, Boolean, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.sql import func
import uuid_utils as uuid

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")

Base = declarative_base()


class HistoryRecord(Base):
    __tablename__ = "history"

    id = Column(
        PG_UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid7())
    )
    memory_id = Column(Text)
    old_memory = Column(Text)
    new_memory = Column(Text)
    event = Column(Text)
    created_at = Column(DateTime(timezone=True), default=func.now())
    updated_at = Column(
        DateTime(timezone=True), default=func.now(), onupdate=func.now()
    )
    is_deleted = Column(Boolean, default=False)
    actor_id = Column(Text)
    role = Column(Text)


class PgsqlManager:
    def __init__(self, database_url: str = None):
        """Initialize the PostgreSQL manager.

        Args:
            database_url: Database connection string. If not provided, will use DATABASE_URL environment variable.
        """
        database_url = database_url or DATABASE_URL

        if not database_url:
            raise ValueError(
                "Database URL is required. Set DATABASE_URL environment variable or provide it as parameter."
            )

        # postgresql+psycopg:// for using psycopg3
        if database_url.startswith("postgresql://"):
            database_url = database_url.replace(
                "postgresql://", "postgresql+psycopg://", 1
            )

        self.engine = create_engine(
            database_url,
            echo=False,  # sql logging
            pool_size=5,
            max_overflow=10,
        )

        self.SessionLocal = sessionmaker(bind=self.engine)
        self._lock = threading.Lock()

        self._initialize_database()

    def _initialize_database(self) -> None:
        """Initialize the database schema."""
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    def add_history(
        self,
        memory_id: str,
        old_memory: Optional[str],
        new_memory: Optional[str],
        event: str,
        *,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
        is_deleted: bool = False,
        actor_id: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        with self._lock:
            try:
                with self.SessionLocal() as session:
                    history_record = HistoryRecord(
                        memory_id=memory_id,
                        old_memory=old_memory,
                        new_memory=new_memory,
                        event=event,
                        is_deleted=is_deleted,
                        actor_id=actor_id,
                        role=role,
                    )

                    # Override timestamps if provided
                    if created_at:
                        history_record.created_at = created_at
                    if updated_at:
                        history_record.updated_at = updated_at

                    session.add(history_record)
                    session.commit()

            except Exception as e:
                logger.error(f"Failed to add history record: {e}")
                raise

    def get_history(self, memory_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            try:
                with self.SessionLocal() as session:
                    records = (
                        session.query(HistoryRecord)
                        .filter(HistoryRecord.memory_id == memory_id)
                        .order_by(
                            HistoryRecord.created_at.asc(),
                            HistoryRecord.updated_at.asc(),
                        )
                        .all()
                    )

                    return [
                        {
                            "id": record.id,
                            "memory_id": record.memory_id,
                            "old_memory": record.old_memory,
                            "new_memory": record.new_memory,
                            "event": record.event,
                            "created_at": record.created_at,
                            "updated_at": record.updated_at,
                            "is_deleted": record.is_deleted,
                            "actor_id": record.actor_id,
                            "role": record.role,
                        }
                        for record in records
                    ]

            except Exception as e:
                logger.error(f"Failed to get history records: {e}")
                raise

    def reset(self) -> None:
        """Drop and recreate the history table."""
        with self._lock:
            try:
                Base.metadata.drop_all(bind=self.engine)
                Base.metadata.create_all(bind=self.engine)
                logger.info("History table reset completed successfully.")

            except Exception as e:
                logger.error(f"Failed to reset history table: {e}")
                raise

    def close(self) -> None:
        """Close the database engine."""
        if hasattr(self, "engine") and self.engine:
            self.engine.dispose()
            logger.info("Database connections closed.")

    def __del__(self):
        self.close()
