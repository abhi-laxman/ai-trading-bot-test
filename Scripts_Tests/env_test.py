import os

from dotenv import load_dotenv

env = os.environ.get("APP_ENV", "live")
load_dotenv(f".env.{env}")

print("API_KEY:", os.environ.get("API_KEY"))
