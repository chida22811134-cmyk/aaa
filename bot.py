import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters


load_dotenv()


@dataclass
class WBClient:
    base_url: str
    token: str

    def fetch_metrics(self) -> Dict[str, Any]:
        """
        Запрашивает агрегированные метрики из вашего API.
        API должен отдавать JSON с реальными данными.
        """
        if not self.base_url or not self.token:
            return {"error": "WB API is not configured"}

        response = requests.get(
            f"{self.base_url.rstrip('/')}/metrics",
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()


@dataclass
class AIClient:
    base_url: str
    api_key: str
    model: str

    def ask(self, question: str, metrics: Dict[str, Any]) -> str:
        """
        Отправляет вопрос и метрики в LLM (OpenAI-совместимый API).
        """
        if not self.base_url or not self.api_key:
            return "AI API is not configured"

        prompt = (
            "Ты — директор по WB. Отвечай строго на основе данных. "
            "Если данных нет — скажи, чего не хватает.\n\n"
            f"Вопрос: {question}\n\n"
            f"Данные (JSON): {json.dumps(metrics, ensure_ascii=False)}"
        )

        response = requests.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Ты полезный аналитик по WB."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


@dataclass
class AppConfig:
    telegram_token: str
    wb_api_base: str
    wb_api_token: str
    ai_api_base: str
    ai_api_key: str
    ai_model: str


def load_config() -> AppConfig:
    return AppConfig(
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        wb_api_base=os.getenv("WB_API_BASE", ""),
        wb_api_token=os.getenv("WB_API_TOKEN", ""),
        ai_api_base=os.getenv("AI_API_BASE", ""),
        ai_api_key=os.getenv("AI_API_KEY", ""),
        ai_model=os.getenv("AI_MODEL", "gpt-4o-mini"),
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Привет! Я ИИ-директор по WB. Задай вопрос, например: "
        "\n— Что сегодня требует внимания? "
        "\n— Где я теряю деньги? "
        "\n— Что делать с товаром X? "
        "\n— Куда лучше отгружаться на следующей неделе?"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Просто напиши вопрос по магазину. "
        "Я отвечу на основе метрик из WB API."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    question = update.message.text.strip()
    config: AppConfig = context.bot_data["config"]
    wb_client: WBClient = context.bot_data["wb_client"]
    ai_client: AIClient = context.bot_data["ai_client"]

    try:
        metrics = wb_client.fetch_metrics()
    except requests.RequestException as exc:
        await update.message.reply_text(
            f"Не удалось получить данные WB API: {exc}"
        )
        return

    answer = ai_client.ask(question, metrics)
    await update.message.reply_text(answer)


def build_app(config: AppConfig) -> Application:
    wb_client = WBClient(base_url=config.wb_api_base, token=config.wb_api_token)
    ai_client = AIClient(
        base_url=config.ai_api_base,
        api_key=config.ai_api_key,
        model=config.ai_model,
    )

    application = Application.builder().token(config.telegram_token).build()
    application.bot_data["config"] = config
    application.bot_data["wb_client"] = wb_client
    application.bot_data["ai_client"] = ai_client

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    return application


def main() -> None:
    config = load_config()
    if not config.telegram_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is required")

    app = build_app(config)
    app.run_polling()


if __name__ == "__main__":
    main()
