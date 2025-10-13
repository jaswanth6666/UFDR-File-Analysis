import streamlit as st
import pandas as pd
import spacy
import plotly.express as px
import plotly.graph_objects as go
import re
import networkx as nx
import zipfile
import xml.etree.ElementTree as ET
import io
import google.generativeai as genai
from datetime import datetime
import textwrap

# --- CONFIGURATION & UI STYLING ---
st.set_page_config(layout="wide", page_title="Drishyam AI Co-Pilot", initial_sidebar_state="auto")

# Custom CSS for the "Mission Control" look
st.markdown("""
<style>
    #MainMenu, footer, header {visibility: hidden;}
    .main .block-container {
        padding-top: 2rem; padding-bottom: 2rem; padding-left: 5rem; padding-right: 5rem;
    }
    [data-testid="stMetric"] {
        background-color: #1a1b25;
        border: 1px solid #4A4A4A;
        border-radius: 10px;
        padding: 15px;
    }
    .st-emotion-cache-1gulkj5 {
        border: 2px dashed #4A4A4A;
        border-radius: 10px;
        background-color: #1a1b25;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] {
        height: 50px; background-color: transparent; border-radius: 4px 4px 0px 0px; gap: 8px;
    }
    .stTabs [aria-selected="true"] { background-color: #262730; }
</style>
""", unsafe_allow_html=True)

# --- SECURE API KEY MANAGEMENT & BACKEND (UNCHANGED) ---
try:
    YOUR_GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    genai.configure(api_key=YOUR_GOOGLE_API_KEY)
    model = genai.GenerativeModel('gemini-2.5-flash')
except (FileNotFoundError, KeyError, Exception):
    model = None
nlp = spacy.load('en_core_web_sm')
SUSPICIOUS_KEYWORDS = ['parcel', 'meeting', 'samaan', 'payment', 'delivery', 'weapon', 'attack', 'shipment', 'guest']
STOP_WORDS = ['a', 'an', 'the', 'in', 'on', 'for', 'of', 'is', 'are', 'was', 'were', 'show', 'me', 'find', 'about', 'records', 'containing', 'summarize', 'involving', 'person', 'named', 'chats', 'who', 'what', 'where', 'when', 'why', 'how', 'via', 'with', 'tell', 'list', 'all']
@st.cache_data
def parse_and_enrich_ufdr(uploaded_file):
    chats_data = []
    file_bytes = uploaded_file.getvalue()
    with zipfile.ZipFile(io.BytesIO(file_bytes), 'r') as zf:
        with zf.open('report.xml') as xml_file:
            tree = ET.parse(xml_file); root = tree.getroot()
            for msg in root.findall('.//Chats/Message'): chats_data.append({'timestamp': msg.find('Timestamp').text, 'sender_phone': msg.find('Sender').text, 'receiver_phone': msg.find('Receiver').text, 'message_text': msg.find('Content').text})
        with zf.open('contacts.csv') as csv_file: contacts_df = pd.read_csv(io.TextIOWrapper(csv_file, 'utf-8'))
    chats_df = pd.DataFrame(chats_data)
    merged_df = pd.merge(chats_df, contacts_df, left_on='sender_phone', right_on='phone_number', how='left').rename(columns={'name': 'sender_name', 'alias': 'sender_alias'}).drop('phone_number', axis=1)
    merged_df = pd.merge(merged_df, contacts_df, left_on='receiver_phone', right_on='phone_number', how='left').rename(columns={'name': 'receiver_name', 'alias': 'receiver_alias'}).drop('phone_number', axis=1)
    merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
    for col in ['sender_name', 'sender_alias', 'receiver_name', 'receiver_alias']:
        merged_df[col] = merged_df[col].fillna('Unknown')
    enriched_rows = []
    for index, row in merged_df.iterrows():
        text = str(row['message_text']); threat_score = sum(1 for keyword in SUSPICIOUS_KEYWORDS if keyword in text.lower()); doc = nlp(text)
        spacy_entities = {ent.label_: ent.text for ent in doc.ents if ent.label_ in ['PERSON', 'GPE', 'ORG']}
        custom_entities = {'UPI_IDs': re.findall(r'\b\w+@\w+\b', text), 'CRYPTO_WALLETS': re.findall(r'\b(1[a-zA-Z0-9]{25,33}|bc1[a-zA-Z0-9]{25,39}|0x[a-fA-F0-9]{40})\b', text), 'VEHICLE_NOs': re.findall(r'\b[A-Z]{2}\s\d{1,2}\s[A-Z]{1,2}\s\d{1,4}\b', text)}
        custom_entities = {k: v for k, v in custom_entities.items() if v}
        all_entities = {**spacy_entities, **custom_entities}
        new_row = row.to_dict(); new_row['threat_score'] = threat_score; new_row['entities'] = all_entities if all_entities else None
        enriched_rows.append(new_row)
    return pd.DataFrame(enriched_rows)
def generate_offline_summary(query, filtered_df):
    if filtered_df.empty: return "No data available for summary."
    all_entities = filtered_df['entities'].dropna().tolist(); unique_entities = {}
    for entity_dict in all_entities:
        for entity_type, entity_value in entity_dict.items():
            if entity_type not in unique_entities: unique_entities[entity_type] = set()
            if isinstance(entity_value, list): unique_entities[entity_type].update(entity_value)
            else: unique_entities[entity_type].add(entity_value)
    summary_md = f"#### Intelligence Insights for: \"{query}\"\n* **Total Relevant Communications Found:** {len(filtered_df)}\n* **Highest Threat Score Detected:** {filtered_df['threat_score'].max()}\n\n##### Key Entities Discovered by Offline AI:\n"
    if not unique_entities: summary_md += "- No specific entities were extracted.\n"
    else:
        for entity_type, entity_set in unique_entities.items():
            display_type = entity_type.replace('_', ' ').title(); display_items = ", ".join(list(entity_set)[:5])
            summary_md += f"- **{display_type}:** {display_items}\n"
    return summary_md
def get_online_ai_summary(query, filtered_df):
    if model is None or filtered_df.empty: return "Online AI model not available or no data to summarize."
    chat_context = ""
    for index, row in filtered_df.head(25).iterrows(): chat_context += f"- {row['timestamp']}: {row['sender_name']} to {row['receiver_name']}: {row['message_text']}\n"
    prompt = f"""
    **[YOUR TASK]**
    Your ONLY job is to act as a Specialized AI Forensic Analyst and generate a concise intelligence summary based *exclusively* on the evidence provided.

    **[CONTEXT]**
    An investigator has asked a question about a forensic report. Your system has found the most relevant chat messages as evidence.

    **[INVESTIGATOR'S QUERY]:**
    "{query}"

    **[RELEVANT EVIDENCE LOG]:**
    {chat_context}

    **[STRICT INSTRUCTIONS & OUTPUT FORMAT]**
    1.  **DO NOT** introduce yourself.
    2.  **DO NOT** explain your capabilities, purpose, or ethical principles.
    3.  **DO NOT** ask how you can help.
    4.  **IMMEDIATELY** begin your response with the summary.
    5.  Base your answer **ONLY** on the evidence provided in the log. Do not add any external information.
    6.  The summary MUST follow this exact format:
        - **Main Subject:** A one-sentence summary of the main topic.
        - **Key Entities Involved:** List the key people, locations, or financial accounts mentioned in the evidence.
        - **Suspicious Activity:** Note any potential illegal or suspicious activities discussed in the evidence.
        - **Suggested Next Steps:** Based on the evidence, suggest what the investigator should look for next.

    Generate the intelligence summary now.
    """

    try:
        response = model.generate_content(prompt); return response.text
    except Exception as e:
        return f"Could not generate summary. Error: {e}"
def generate_network_graph(df):
    if df.empty: return None
    df = df.copy(); df['sender_display'] = df.apply(lambda r: r['sender_alias'] if r['sender_alias'] != 'Unknown' else r['sender_name'], axis=1); df['receiver_display'] = df.apply(lambda r: r['receiver_alias'] if r['receiver_alias'] != 'Unknown' else r['receiver_name'], axis=1)
    G = nx.from_pandas_edgelist(df, 'sender_display', 'receiver_display', create_using=nx.DiGraph())
    if G.number_of_nodes() == 0: return None
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    edge_x, edge_y = [], [];
    for edge in G.edges(): x0, y0 = pos[edge[0]]; x1, y1 = pos[edge[1]]; edge_x.extend([x0, x1, None]); edge_y.extend([y0, y1, None])
    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')
    node_x, node_y, node_text = [], [], []
    for node in G.nodes(): x, y = pos[node]; node_x.append(x); node_y.append(y); node_text.append(str(node))
    node_trace = go.Scatter(x=node_x, y=node_y, mode='markers', hoverinfo='text', text=node_text, marker=dict(showscale=True, colorscale='YlGnBu', reversescale=True, color=[], size=10, colorbar=dict(thickness=15, title='Node Connections', xanchor='left', title_side='right'), line_width=2))
    node_adjacencies, node_info = [], []
    for node, adjacencies in enumerate(G.adjacency()):
        node_adjacencies.append(len(adjacencies[1])); node_info.append(f'{node_text[node]}<br># of connections: {str(len(adjacencies[1]))}')
    node_trace.marker.color = node_adjacencies; node_trace.text = node_info
    fig = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(title=dict(text='<br>Interconnectivity Network', font=dict(size=16)), showlegend=False, hovermode='closest', margin=dict(b=20,l=5,r=5,t=40), annotations=[dict(text="Drag nodes to rearrange. Hover for details.", showarrow=False, xref="paper", yref="paper", x=0.005, y=-0.002)], xaxis=dict(showgrid=False, zeroline=False, showticklabels=False), yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
    fig.update_layout(plot_bgcolor='#1a1b25', paper_bgcolor='#0E1117', title_font_color='#FAFAFA', font_color='#FAFAFA')
    return fig
def calculate_mission_overview(df):
    total_messages = len(df)
    high_threat_messages = len(df[df['threat_score'] > 0])
    total_entities = df['entities'].dropna().apply(lambda x: len(x)).sum()
    return total_messages, high_threat_messages, int(total_entities)
def generate_formatted_report_text(query, filtered_df, case_name):
    offline_summary_text = generate_offline_summary(query, filtered_df).replace("####", "").replace("#####", "").replace("* **", "- ").replace("**", "")
    report = "================================================================================\n"
    report += "                   DRISHYAM AI CO-PILOT - INTELLIGENCE REPORT\n"
    report += "================================================================================\n\n"
    report += f"CASE FILE   : {case_name}\n"; report += f"QUERY       : {query}\n"; report += f"GENERATED ON: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    report += "--------------------------------------------------------------------------------\n"; report += "1. AI-GENERATED INSIGHTS (100% OFFLINE & SECURE)\n"; report += "--------------------------------------------------------------------------------\n"
    report += offline_summary_text + "\n\n"; report += "--------------------------------------------------------------------------------\n"; report += "2. DETAILED EVIDENCE LOG\n"; report += "--------------------------------------------------------------------------------\n"
    col_widths = {'timestamp': 20, 'sender': 25, 'receiver': 25, 'message': 80, 'score': 5}
    header = (f"{'Timestamp':<{col_widths['timestamp']}} {'Sender':<{col_widths['sender']}} {'Receiver':<{col_widths['receiver']}} {'Message Text':<{col_widths['message']}} {'Score':<{col_widths['score']}}\n")
    report += header; report += "-" * (sum(col_widths.values()) + len(col_widths) -1) + "\n"
    for index, row in filtered_df.iterrows():
        ts = str(row['timestamp']); sender = str(row['sender_name']); receiver = str(row['receiver_name']); score = str(row['threat_score'])
        message_lines = textwrap.wrap(str(row['message_text']), width=col_widths['message'])
        first_line = (f"{ts:<{col_widths['timestamp']}} {sender[:col_widths['sender']]:<{col_widths['sender']}} {receiver[:col_widths['receiver']]:<{col_widths['receiver']}} {message_lines[0] if message_lines else '':<{col_widths['message']}} {score:<{col_widths['score']}}\n")
        report += first_line
        for line in message_lines[1:]:
            report += (" " * (col_widths['timestamp'] + col_widths['sender'] + col_widths['receiver'] + 3) + f"{line:<{col_widths['message']}}\n")
    return report

# --- UI with Stable Sidebar and Main Page Tabs ---
with st.sidebar:
    st.title("Drishyam AI Co-Pilot")
    st.info("A prototype built for the Smart India Hackathon.")
    st.write("---")
    if 'enriched_df' in st.session_state:
        st.header("Generate Report")
        report_df = st.session_state.get('display_df', st.session_state.enriched_df)
        report_query = st.session_state.get('search_query', "High-Threat Message Analysis")
        report_data = generate_formatted_report_text(report_query, report_df, st.session_state.file_name)
        st.download_button(
            label="Download Intelligence Report",
            data=report_data,
            file_name=f"Intelligence_Report_{st.session_state.file_name}.txt",
            mime="text/plain"
        )

st.title("Case File Ingestion")
uploaded_file = st.file_uploader("Upload a simulated UFDR case file to begin analysis", type=['ufdr'], label_visibility="collapsed")
st.info("""
        **Welcome to the Drishyam AI Co-Pilot: A Prototype for the Smart India Hackathon.**

        This demonstration utilizes a **high-fidelity simulated UFDR case file**, as real evidence files are legally protected. The required `Case-File-001.ufdr` file has been provided along with our PPT submission for your convenience.

        **Your mission is to upload the file and witness our AI in action.**

        Uploading the file will activate our multi-layered AI engine. In seconds, it will:
        - Analyze 800+ communications for threats.
        - Extract hundreds of critical entities (people, locations, financial accounts).
        - Build a complete, interactive network graph of the entire conspiracy.

        ---
        **To see the full power of the AI, try asking these questions in the 'Intelligence Brief (Q&A)' view:**
        - `Who are the main suspects involved in payments?`
        - `Summarize the meetings in Delhi involving the Handler`
        - `Show me messages about parcels or shipments`
    """)
if uploaded_file is not None:
    if 'enriched_df' not in st.session_state or st.session_state.get('file_name') != uploaded_file.name:
        with st.spinner(f"Parsing and analyzing '{uploaded_file.name}'..."):
            enriched_df = parse_and_enrich_ufdr(uploaded_file)
            st.session_state.enriched_df = enriched_df
            st.session_state.file_name = uploaded_file.name
            st.session_state.overview_stats = calculate_mission_overview(enriched_df)
    
    enriched_df = st.session_state.enriched_df
    total_messages, high_threat_messages, total_entities = st.session_state.overview_stats

    st.success(f"Successfully ingested and analyzed '{uploaded_file.name}'.")
    
    st.header("Mission Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Messages Analyzed", f"{total_messages}")
    col2.metric("High-Threat Messages", f"{high_threat_messages}")
    col3.metric("Total Entities Extracted", f"{total_entities}")
    st.write("---")

    search_query = st.text_input("Ask a question about the data...", placeholder="e.g., list all communications with foreign numbers")
    st.session_state.search_query = search_query

    if search_query:
        cleaned_query = re.sub(r'[^\w\s]', '', search_query.lower())
        keywords = [word for word in cleaned_query.split() if word not in STOP_WORDS]
        if keywords: search_pattern = '|'.join(keywords); display_df = enriched_df[enriched_df['message_text'].str.contains(search_pattern, case=False, na=False)]
        else: display_df = pd.DataFrame(columns=enriched_df.columns)
    else:
        display_df = enriched_df[enriched_df['threat_score'] > 0]

    display_df = display_df.sort_values(by='threat_score', ascending=False)
    st.session_state.display_df = display_df

    tab1, tab2, tab3, tab4 = st.tabs(["Intelligence Brief", "Evidence Log", "Link Analysis", "Analytics"])

    with tab1:
        if search_query and not display_df.empty:
            with st.container(border=True):
                offline_summary = generate_offline_summary(search_query, display_df)
                st.markdown(offline_summary)
            if model is not None:
                if st.button("Generate Advanced Narrative Summary (Online Demo)"):
                    with st.spinner("Connecting to external AI..."):
                        online_summary = get_online_ai_summary(search_query, display_df)
                        st.markdown(online_summary)
        elif search_query and display_df.empty:
            st.info("No evidence found matching your query.")
        else:
            st.info("Ask a question in the search bar above to generate an AI-powered intelligence brief. The default view shows all high-threat messages.")

    with tab2:
        st.dataframe(display_df[['timestamp', 'sender_name', 'receiver_name', 'message_text', 'threat_score']], use_container_width=True, height=600)

    with tab3:
        with st.spinner("Generating interactive network graph..."):
            graph_df = display_df if search_query else enriched_df
            network_fig = generate_network_graph(graph_df)
            if network_fig: st.plotly_chart(network_fig, use_container_width=True)
            else: st.warning("Could not generate a network graph for this selection.")

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.subheader("Key Entities Found")
                all_entities = display_df['entities'].dropna().tolist(); display_entities = {}
                for entity_dict in all_entities:
                    for entity_type, entity_value in entity_dict.items():
                        if entity_type not in display_entities: display_entities[entity_type] = set()
                        if isinstance(entity_value, list): display_entities[entity_type].update(entity_value)
                        else: display_entities[entity_type].add(entity_value)
                if not display_entities: st.info("No key entities found.")
                else:
                    for entity_type, entity_set in display_entities.items():
                        st.markdown(f"**{entity_type.replace('_', ' ')}**"); st.markdown(f"> {', '.join(list(entity_set)[:5])}")
        with col2:
            with st.container(border=True):
                st.subheader("Communication Timeline")
                if not display_df.empty:
                    fig = px.histogram(display_df, x='timestamp', title="Message Frequency Over Time", nbins=30); fig.update_layout(bargap=0.2, plot_bgcolor='#1a1b25')
                    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Please upload a simulated UFDR file to begin analysis.")