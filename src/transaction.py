from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field

from common_framework.guardrails.sanitizer import PIISanitizer, RedactionStrategy

_retrieval_sanitizer = PIISanitizer(default_strategy=RedactionStrategy.MASK)


class Transaction(BaseModel):
    """
    Unified domain entity and input schema representing a bank transaction.
    Provides schema validation, PII masking, retrieval text formatting,
    and serialization utilities.
    """

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    TransactionID: str = Field(default="N/A", examples=["TXN10293"])
    AccountID: str = Field(default="N/A", examples=["ACC9821"])
    TransactionAmount: float = Field(default=0.0, ge=0.0, examples=[2450.50])
    TransactionDate: str = Field(default="N/A", examples=["2024-05-12 14:35:00"])
    TransactionType: str = Field(default="N/A", examples=["Debit"])
    Location: str = Field(default="N/A", examples=["New York"])
    DeviceID: str = Field(default="N/A", examples=["DEV_048"])
    IPAddress: str = Field(default="N/A", alias="IP Address", examples=["192.168.1.45"])
    MerchantID: str = Field(default="N/A", examples=["MERCH_003"])
    Channel: str = Field(default="Online", examples=["Online"])
    CustomerAge: int = Field(default=35, ge=0, examples=[32])
    CustomerOccupation: str = Field(default="Engineer", examples=["Engineer"])
    TransactionDuration: int = Field(default=30, ge=0, examples=[12])
    LoginAttempts: int = Field(default=1, ge=0, examples=[3])
    AccountBalance: float = Field(default=0.0, ge=0.0, examples=[1200.00])
    PreviousTransactionDate: Optional[str] = Field(default="N/A", examples=["2024-05-11 10:00:00"])

    def __init__(self, data: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        if data is not None and isinstance(data, dict):
            super().__init__(**{**data, **kwargs})
        else:
            super().__init__(**kwargs)

    @classmethod
    def mask_identifier(cls, val: str, prefix_len: int = 3) -> str:
        """Utility to mask sensitive identifiers (e.g. ACC_12345 -> ACC_***)."""
        if not val or val == "N/A":
            return "N/A"
        if len(val) <= prefix_len:
            return "***"
        return f"{val[:prefix_len]}***"

    def to_retrieval_text(self, protect_sensitive: bool = True) -> str:
        """
        Build optimized text representation for semantic and lexical fraud rule retrieval.
        Explicitly includes domain fraud attributes (amount, balance ratio, channel, duration, etc.)
        and sanitizes sensitive identifiers (AccountID, TransactionID, raw IP).
        """
        device_lower = str(self.DeviceID).lower()
        device_desc = (
            "Unknown Device"
            if "unknown" in device_lower
            else (self.mask_identifier(self.DeviceID) if protect_sensitive else self.DeviceID)
        )

        acc_str = self.mask_identifier(self.AccountID) if protect_sensitive else self.AccountID
        txn_str = self.mask_identifier(self.TransactionID) if protect_sensitive else self.TransactionID
        ip_str = "[PROTECTED_IP]" if protect_sensitive else self.IPAddress

        bal_ratio = (self.TransactionAmount / self.AccountBalance) if self.AccountBalance > 0 else 0.0

        raw_repr = (
            f"Transaction Amount: ${self.TransactionAmount:.2f}, Type: {self.TransactionType}, "
            f"Channel: {self.Channel}, Location: {self.Location}, Merchant: {self.MerchantID}, "
            f"Account Balance: ${self.AccountBalance:.2f}, Amount-to-Balance Ratio: {bal_ratio:.2%}, "
            f"Customer Age: {self.CustomerAge}, Occupation: {self.CustomerOccupation}, "
            f"Duration: {self.TransactionDuration}s, Login Attempts: {self.LoginAttempts}, "
            f"Device Indicator: {device_desc}, Date: {self.TransactionDate}, "
            f"Protected Account: {acc_str}, Protected Txn: {txn_str}, IP Indicator: {ip_str}. "
            f"Context: {self.TransactionType} in {self.Location} via {self.Channel}."
        )

        if protect_sensitive:
            sanitized = _retrieval_sanitizer.sanitize(raw_repr)
            return sanitized.sanitized_text
        return raw_repr

    def to_string_for_embedding(self, protect_sensitive: bool = True) -> str:
        """Converts transaction details into a protected string representation for embeddings and retrieval."""
        return self.to_retrieval_text(protect_sensitive=protect_sensitive)

    def to_dict(self) -> Dict[str, Any]:
        """Converts transaction attributes to a standard dictionary with legacy and public aliases."""
        return {
            "TransactionID": self.TransactionID,
            "AccountID": self.AccountID,
            "TransactionAmount": self.TransactionAmount,
            "TransactionDate": self.TransactionDate,
            "TransactionType": self.TransactionType,
            "Location": self.Location,
            "DeviceID": self.DeviceID,
            "IP Address": self.IPAddress,
            "IPAddress": self.IPAddress,
            "MerchantID": self.MerchantID,
            "Channel": self.Channel,
            "CustomerAge": self.CustomerAge,
            "CustomerOccupation": self.CustomerOccupation,
            "TransactionDuration": self.TransactionDuration,
            "LoginAttempts": self.LoginAttempts,
            "AccountBalance": self.AccountBalance,
            "PreviousTransactionDate": self.PreviousTransactionDate,
        }
