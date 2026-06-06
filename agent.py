import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, filters, ContextTypes
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

search_tool = TavilySearchResults(
    max_results=3,
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)

agent = create_react_agent(llm, tools=[search_tool])

SYSTEM_PROMPT = """You are a helpful AI assistant.
Always reply in the same language the user writes in.
When you need current information, use the search tool.
Be concise and helpful."""

user_histories = {}

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 Assalam o Alaikum! Main aapka AI assistant hun!\n\n"
        "🔍 Main internet se search kar sakta hun\n"
        "🌐 Kisi bhi language mein baat kar sakta hun\n"
        "💬 /help — commands dekhne ke liye\n\n"
        "Koi bhi sawaal poochein!"
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📋 Commands:\n\n"
        "/start — Bot shuru karo\n"
        "/help — Yeh message dekho\n"
        "/clear — Chat history clear karo\n\n"
        "Koi bhi sawaal poochein! 🤖"
    )

async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_histories[user_id] = []
    await update.message.reply_text("✅ Chat history clear ho gayi!")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_text = update.message.text

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action="typing"
    )

    try:
        history = user_histories.get(user_id, [])
        history.append(HumanMessage(content=user_text))

        result = agent.invoke({
            "messages": [SystemMessage(content=SYSTEM_PROMPT)] + history
        })

        response = result["messages"][-1].content
        history.append(result["messages"][-1])
        user_histories[user_id] = history

        await update.message.reply_text(response)

    except Exception as e:
        await update.message.reply_text("⚠️ Kuch error aayi, dobara try karo!")

app = ApplicationBuilder().token(os.getenv("TELEGRAM_BOT_TOKEN")).build()
app.add_handler(CommandHandler("start", start))
app.add_handler(CommandHandler("help", help_command))
app.add_handler(CommandHandler("clear", clear))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
print("Bot chal raha hai...")
app.run_polling()