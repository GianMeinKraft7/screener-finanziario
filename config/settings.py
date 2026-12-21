import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

class Settings:
    TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "")
    FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")
    SEC_USER_AGENT_NAME = os.getenv("SEC_USER_AGENT_NAME", "ScreenerUser")
    SEC_USER_AGENT_EMAIL = os.getenv("SEC_USER_AGENT_EMAIL", "user@example.com")

    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

    @classmethod
    def get_sec_user_agent(cls) -> str:
        return f"{cls.SEC_USER_AGENT_NAME} {cls.SEC_USER_AGENT_EMAIL}"
