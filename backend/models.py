from datetime import datetime,timezone
from sqlalchemy import DateTime,Float,Integer,String,JSON
from sqlalchemy.orm import Mapped,mapped_column
from .database import Base
class Inspection(Base):
    __tablename__="inspections"
    id:Mapped[int]=mapped_column(Integer,primary_key=True,index=True)
    filename:Mapped[str]=mapped_column(String(255))
    predicted_class:Mapped[str]=mapped_column(String(80))
    confidence:Mapped[float]=mapped_column(Float)
    probabilities:Mapped[dict]=mapped_column(JSON)
    created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),default=lambda:datetime.now(timezone.utc))
