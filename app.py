import os
import streamlit as st
import pandas as pd
from groq import Groq
from hindsight_client import Hindsight

# -------------------------------
# APP CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Invoice Exception Agent",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Invoice Exception Agent")
st.caption("AI-powered invoice verification with long-term memory")

BANK_ID = "ap-agent"

# API keys are read from environment variables.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HINDSIGHT_API_KEY = os.getenv("HINDSIGHT_API_KEY")

HINDSIGHT_BASE_URL = os.getenv(
    "HINDSIGHT_BASE_URL",
    "https://api.hindsight.vectorize.io"
)

# -------------------------------
# CONNECT TO HINDSIGHT
# -------------------------------

@st.cache_resource
def get_memory_client():
    if not HINDSIGHT_API_KEY:
        return None

    client = Hindsight(
        base_url=HINDSIGHT_BASE_URL,
        api_key=HINDSIGHT_API_KEY
    )

    try:
        client.create_bank(
            bank_id=BANK_ID,
            name="Accounts Payable Agent"
        )
    except Exception:
        pass

    return client


def recall_memory(vendor):
    client = get_memory_client()

    if client is None:
        return []

    try:
        result = client.recall(
            bank_id=BANK_ID,
            query=f"{vendor} previous invoice freight approvals and payment decisions"
        )
        return [item.text for item in result.results]

    except Exception as error:
        st.warning(f"Memory unavailable: {error}")
        return []


def save_memory(vendor, decision):
    client = get_memory_client()

    if client is None:
        st.error("Hindsight API key is not configured.")
        return False

    try:
        client.retain(
            bank_id=BANK_ID,
            content=f"Vendor: {vendor}. Human-approved policy: {decision}"
        )
        return True

    except Exception as error:
        st.error(f"Could not save memory: {error}")
        return False


# -------------------------------
# INVOICE VALIDATION
# -------------------------------

def check_invoice(invoice, all_invoices):

    problems = []

    if all_invoices["invoice_id"].duplicated(
        keep=False
    ).any():
        if (
            all_invoices["invoice_id"] == invoice["invoice_id"]
        ).sum() > 1:
            problems.append("Duplicate invoice ID")

    if invoice["invoice_base_amount"] != invoice["po_base_amount"]:
        problems.append("Base amount mismatch")

    if invoice["freight_amount"] > invoice["freight_limit"]:
        problems.append("Freight exceeds allowed limit")

    return problems


# -------------------------------
# GROQ AI RECOMMENDATION
# -------------------------------

def get_ai_recommendation(invoice, problems, memories):

    if not GROQ_API_KEY:
        return (
            "Groq API key is not configured. "
            "Please review the detected exceptions manually."
        )

    client = Groq(api_key=GROQ_API_KEY)

    prompt = f"""
    You are an Accounts Payable Invoice Exception Agent.

    Analyze this invoice:

    Vendor: {invoice['vendor']}
    Invoice ID: {invoice['invoice_id']}
    Invoice amount: {invoice['invoice_base_amount']}
    PO amount: {invoice['po_base_amount']}
    Freight amount: {invoice['freight_amount']}
    Contract freight limit: {invoice['freight_limit']}

    Detected problems: {problems}

    Previous human decisions from memory:
    {memories}

    Give:
    1. Explanation of the exception.
    2. Relevant previous decision, if available.
    3. Recommended next action.

    Never automatically approve an invoice.
    Human verification is required.
    Do not treat a previous approval as permission
    to approve a new invoice automatically.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# -------------------------------
# SIDEBAR SETTINGS
# -------------------------------

st.sidebar.header("Agent Settings")

memory_enabled = st.sidebar.toggle(
    "Hindsight Memory",
    value=True
)

st.sidebar.write(
    "Memory ON: Previous human decisions are recalled."
)

st.sidebar.write(
    "Memory OFF: Only current invoice rules are used."
)


# -------------------------------
# UPLOAD INVOICES
# -------------------------------

st.header("1. Upload Invoice Data")

uploaded_file = st.file_uploader(
    "Upload invoice CSV",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    required_columns = [
        "invoice_id",
        "vendor",
        "po_number",
        "invoice_base_amount",
        "po_base_amount",
        "freight_amount",
        "freight_limit"
    ]

    if not all(col in df.columns for col in required_columns):
        st.error(
            "CSV is missing required columns. "
            f"Required: {required_columns}"
        )

    else:

        st.success("Invoice data uploaded successfully!")

        st.dataframe(df, use_container_width=True)

        st.header("2. Invoice Analysis")

        selected_index = st.selectbox(
            "Select invoice",
            range(len(df)),
            format_func=lambda i: (
                f"{df.iloc[i]['invoice_id']} - "
                f"{df.iloc[i]['vendor']}"
            )
        )

        invoice = df.iloc[selected_index]

        problems = check_invoice(invoice, df)

        st.subheader("Detected Exceptions")

        if problems:
            for problem in problems:
                st.warning(problem)
        else:
            st.success("No rule-based exceptions detected.")

        # ---------------------------
        # MEMORY RECALL
        # ---------------------------

        st.header("3. Hindsight Memory")

        memories = []

        if memory_enabled:
            memories = recall_memory(invoice["vendor"])

            if memories:
                for memory in memories:
                    st.info(memory)
            else:
                st.info("No previous vendor decisions found.")

        else:
            st.info("Memory is OFF.")

        # ---------------------------
        # AI RECOMMENDATION
        # ---------------------------

        st.header("4. AI Recommendation")

        if st.button("Analyze Invoice"):

            with st.spinner("Analyzing invoice..."):

                try:
                    recommendation = get_ai_recommendation(
                        invoice,
                        problems,
                        memories
                    )

                    st.write(recommendation)

                except Exception as error:
                    st.error(f"AI error: {error}")

        # ---------------------------
        # HUMAN DECISION
        # ---------------------------

        st.header("5. Human Decision & Learning")

        with st.form("decision_form"):

            vendor = str(invoice["vendor"])

            decision = st.text_area(
                "Enter human decision or vendor policy",
                placeholder=(
                    "Example: Freight up to Rs. 2500 "
                    "is allowed under the contract."
                )
            )

            save_button = st.form_submit_button(
                "Save Decision to Hindsight"
            )

            if save_button:

                if not decision.strip():
                    st.error("Please enter a decision.")

                elif save_memory(vendor, decision):
                    st.success(
                        "Human decision successfully saved to memory!"
                    )

        st.header("6. Agent Status")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Invoices", len(df))

        col2.metric(
            "Duplicate IDs",
            int(df["invoice_id"].duplicated().sum())
        )

        col3.metric(
            "Memory Status",
            "ON" if memory_enabled else "OFF"
        )

else:
    st.info("Upload a CSV file to start invoice analysis.")
