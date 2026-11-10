from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class DBModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CustomerCreate(BaseModel):
    customer_no: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    phone: str | None = None
    email: str | None = None


class Customer(DBModel, CustomerCreate):
    id: int
    status: str
    created_at: datetime


class ProductCreate(BaseModel):
    product_no: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=256)
    category: str = "general"
    description: str = ""
    specifications: str = ""


class Product(DBModel, ProductCreate):
    id: int
    created_at: datetime


class OrderCreate(BaseModel):
    order_no: str = Field(min_length=1, max_length=64)
    customer_id: int
    product_id: int
    quantity: int = Field(default=1, ge=1, le=10000)
    status: str = "待发货"
    total_amount: Decimal = Field(ge=0)
    eta: str | None = None
    address: str | None = None


class Order(DBModel, OrderCreate):
    id: int
    refundable: bool
    placed_at: datetime


class Shipment(DBModel):
    id: int
    order_id: int
    carrier: str
    tracking_no: str
    status: str
    last_location: str | None
    eta: str | None
    updated_at: datetime


class RefundCreate(BaseModel):
    order_id: int
    customer_id: int
    reason: str = Field(min_length=1, max_length=500)
    amount: Decimal = Field(ge=0)


class RefundRequest(DBModel, RefundCreate):
    id: int
    request_no: str
    status: str
    created_at: datetime


class TicketCreate(BaseModel):
    customer_id: int
    product_id: int | None = None
    category: str
    subject: str
    description: str
    priority: str = "normal"


class SupportTicket(DBModel, TicketCreate):
    id: int
    ticket_no: str
    status: str
    created_at: datetime


class KnowledgeDocumentCreate(BaseModel):
    doc_no: str
    title: str
    category: str
    content: str
    keywords: str = ""
    version: str = "1.0"


class KnowledgeDocument(DBModel, KnowledgeDocumentCreate):
    id: int
    active: bool
    updated_at: datetime


class KnowledgeSearchResult(BaseModel):
    doc_no: str
    title: str
    category: str
    content: str
    score: int
