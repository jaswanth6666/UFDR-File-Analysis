import streamlit as st
import pandas as pd
import spacy
import plotly.express as px
import plotly.graph_objects as go
import re
import networkx as nx
import google.generativeai as genai

# --- CONFIGURATION & CONSTANTS ---
st.set_page_config(layout="wide", page_title="Drishyam AI Co-Pilot")

# --- PASTE YOUR *NEW* API KEY HERE ---
# IMPORTANT: Use the NEW key you generated after revoking the old one.
# NEW, SECURE LINE
YOUR_GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
# --------------------------------

# Configure the Gemini model
try:
    genai.configure(api_key=YOUR_GOOGLE_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash-latest')
except Exception as e:
    st.error(f"Error configuring AI model. Please check API key. Details: {e}")
    model = None

nlp = spacy.load('en_core_web_sm')
SUSPICIOUS_KEYWORDS = ['parcel', 'meeting', 'samaan', 'payment', 'delivery', 'weapon', 'attack', 'shipment', 'guest']
STOP_WORDS = [
    'a', 'an', 'the', 'in', 'on', 'for', 'of', 'is', 'are', 'was', 'were', 
    'show', 'me', 'find', 'about', 'records', 'containing', 'summarize', 
    'involving', 'person', 'named', 'chats', 'who', 'what', 'where', 'when', 'why', 'how',
    'via', 'with', 'tell', 'list', 'all'
]

# --- DATA LOADING AND PROCESSING ---
@st.cache_data
def load_and_prepare_data():
    contacts_df = pd.read_csv('data/contacts.csv')
    chats_df = pd.read_csv('data/chats.csv')
    merged_df = pd.merge(chats_df, contacts_df, left_on='sender_phone', right_on='phone_number', how='left').rename(columns={'name': 'sender_name', 'alias': 'sender_alias'}).drop('phone_number', axis=1)
    merged_df = pd.merge(merged_df, contacts_df, left_on='receiver_phone', right_on='phone_number', how='left').rename(columns={'name': 'receiver_name', 'alias': 'receiver_alias'}).drop('phone_number', axis=1)
    merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
    for col in ['sender_name', 'sender_alias', 'receiver_name', 'receiver_alias']:
        merged_df[col] = merged_df[col].fillna('Unknown')
    return merged_df

@st.cache_data
def analyze_and_enrich_data(_df):
    enriched_rows = []
    for index, row in _df.iterrows():
        text = str(row['message_text'])
        threat_score = sum(1 for keyword in SUSPICIOUS_KEYWORDS if keyword in text.lower())
        doc = nlp(text)
        spacy_entities = {ent.label_: ent.text for ent in doc.ents if ent.label_ in ['PERSON', 'GPE', 'ORG']}
        custom_entities = {
            'UPI_IDs': re.findall(r'\b\w+@\w+\b', text),
            'CRYPTO_WALLETS': re.findall(r'\b(1[a-zA-Z0-9]{25,33}|bc1[a-zA-Z0-9]{25,39}|0x[a-fA-F0-9]{40})\b', text),
            'VEHICLE_NOs': re.findall(r'\b[A-Z]{2}\s\d{1,2}\s[A-Z]{1,2}\s\d{1,4}\b', text)
        }
        custom_entities = {k: v for k, v in custom_entities.items() if v}
        all_entities = {**spacy_entities, **custom_entities}
        new_row = row.to_dict()
        new_row['threat_score'] = threat_score
        new_row['entities'] = all_entities if all_entities else None
        enriched_rows.append(new_row)
    return pd.DataFrame(enriched_rows)

# --- OFFLINE & ONLINE SUMMARY FUNCTIONS ---
def generate_offline_summary(query, filtered_df):
    if filtered_df.empty:
        return "No data available for summary."
    all_entities = filtered_df['entities'].dropna().tolist()
    unique_entities = {}
    for entity_dict in all_entities:
        for entity_type, entity_value in entity_dict.items():
            if entity_type not in unique_entities: unique_entities[entity_type] = set()
            if isinstance(entity_value, list): unique_entities[entity_type].update(entity_value)
            else: unique_entities[entity_type].add(entity_value)
    summary_md = f"#### Intelligence Insights for: \"{query}\"\n"
    summary_md += f"* **Total Relevant Communications Found:** {len(filtered_df)}\n"
    summary_md += f"* **Highest Threat Score Detected:** {filtered_df['threat_score'].max()}\n\n"
    summary_md += "##### Key Entities Discovered by Offline AI:\n"
    if not unique_entities:
        summary_md += "- No specific entities were extracted from this selection.\n"
    else:
        for entity_type, entity_set in unique_entities.items():
            display_type = entity_type.replace('_', ' ').title()
            display_items = ", ".join(list(entity_set)[:5])
            summary_md += f"- **{display_type}:** {display_items}\n"
    return summary_md

def get_online_ai_summary(query, filtered_df):
    if model is None or filtered_df.empty:
        return "Online AI model not available or no data to summarize."
    chat_context = ""
    for index, row in filtered_df.head(25).iterrows():
        chat_context += f"- {row['timestamp']}: {row['sender_name']} to {row['receiver_name']}: {row['message_text']}\n"
    prompt = f"""
    You are an AI assistant for a law enforcement investigator. Your task is to analyze a set of chat messages and provide a concise intelligence summary.
    The investigator's query was: "{query}"
    Here are the most relevant chat messages found:
    {chat_context}
    Based ONLY on the messages provided, please provide a summary in the following format:
    - **Main Subject:** A one-sentence summary of the main topic.
    - **Key Entities Involved:** List the key people, locations, or financial accounts mentioned.
    - **Suspicious Activity:** Note any potential illegal or suspicious activities discussed.
    - **Suggested Next Steps:** Suggest what the investigator should look for next.
    """
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Could not generate summary. Error: {e}"

# --- PLOTLY-BASED GRAPH FUNCTION ---
def generate_network_graph(df):
    if df.empty: return None
    df = df.copy()
    df['sender_display'] = df.apply(lambda r: r['sender_alias'] if r['sender_alias'] != 'Unknown' else r['sender_name'], axis=1)
    df['receiver_display'] = df.apply(lambda r: r['receiver_alias'] if r['receiver_alias'] != 'Unknown' else r['receiver_name'], axis=1)
    G = nx.from_pandas_edgelist(df, 'sender_display', 'receiver_display', create_using=nx.DiGraph())
    if G.number_of_nodes() == 0: return None
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    edge_x, edge_y = [], []
    for edge in G.edges(): x0, y0 = pos[edge[0]]; x1, y1 = pos[edge[1]]; edge_x.extend([x0, x1, None]); edge_y.extend([y0, y1, None])
    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')
    node_x, node_y, node_text = [], [], []
    for node in G.nodes(): x, y = pos[node]; node_x.append(x); node_y.append(y); node_text.append(str(node))
    node_trace = go.Scatter(x=node_x, y=node_y, mode='markers', hoverinfo='text', text=node_text,
                            marker=dict(showscale=True, colorscale='YlGnBu', reversescale=True, color=[], size=10,
                                        colorbar=dict(thickness=15, title='Node Connections', xanchor='left', title_side='right'),
                                        line_width=2))
    node_adjacencies, node_info = [], []
    for node, adjacencies in enumerate(G.adjacency()):
        node_adjacencies.append(len(adjacencies[1]))
        node_info.append(f'{node_text[node]}<br># of connections: {str(len(adjacencies[1]))}')
    node_trace.marker.color = node_adjacencies
    node_trace.text = node_info
    fig = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(title=dict(text='<br>Interconnectivity Network', font=dict(size=16)),
                        showlegend=False, hovermode='closest', margin=dict(b=20,l=5,r=5,t=40),
                        annotations=[dict(text="Drag nodes to rearrange. Hover for details.", showarrow=False, xref="paper", yref="paper", x=0.005, y=-0.002)],
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
    return fig

# --- USER INTERFACE ---
st.title("🕵️ Drishyam AI Co-Pilot")
st.write("An AI-powered UFDR Analysis Tool to accelerate digital forensic investigations.")

master_df = load_and_prepare_data()
enriched_df = analyze_and_enrich_data(master_df)

search_query = st.text_input("Ask a question about the data (e.g., 'Who was involved in payments via UPI?')", "")

if search_query:
    cleaned_query = re.sub(r'[^\w\s]', '', search_query.lower())
    keywords = [word for word in cleaned_query.split() if word not in STOP_WORDS]
    if keywords:
        search_pattern = '|'.join(keywords)
        display_df = enriched_df[enriched_df['message_text'].str.contains(search_pattern, case=False, na=False)]
    else:
        display_df = pd.DataFrame(columns=enriched_df.columns)
else:
    display_df = enriched_df[enriched_df['threat_score'] > 0]

display_df = display_df.sort_values(by='threat_score', ascending=False)

# --- THE FINAL "TWO-MODE" SUMMARY SECTION ---
if search_query and not display_df.empty:
    st.subheader("💡 AI-Generated Insights (100% Offline & Secure)")
    offline_summary = generate_offline_summary(search_query, display_df)
    st.markdown(offline_summary)
    
    st.write("---")
    if st.button("Generate Advanced Narrative Summary (Online Demo)"):
        with st.spinner("Connecting to external AI... This demonstrates the capability of a future, private LLM."):
            online_summary = get_online_ai_summary(search_query, display_df)
            st.markdown(online_summary)

elif search_query and display_df.empty:
    st.info("No evidence found matching your query.")

st.header("🔍 Investigation Dashboard")
col1, col2 = st.columns((2, 1.2))
with col1:
    st.subheader("Evidence Log")
    st.dataframe(display_df[['timestamp', 'sender_name', 'receiver_name', 'message_text', 'threat_score']], height=750, use_container_width=True)
with col2:
    st.subheader("Key Entities Found")
    all_entities = display_df['entities'].dropna().tolist()
    display_entities = {}
    for entity_dict in all_entities:
        for entity_type, entity_value in entity_dict.items():
            if entity_type not in display_entities: display_entities[entity_type] = set()
            if isinstance(entity_value, list): display_entities[entity_type].update(entity_value)
            else: display_entities[entity_type].add(entity_value)
    if not display_entities:
        st.info("No key entities found in the current selection.")
    else:
        for entity_type, entity_set in display_entities.items():
            st.markdown(f"**{entity_type.replace('_', ' ')}**")
            st.markdown(f"> {', '.join(list(entity_set)[:5])}")
    st.subheader("Communication Timeline")
    if not display_df.empty:
        fig = px.histogram(display_df, x='timestamp', title="Message Frequency Over Time", nbins=30)
        fig.update_layout(bargap=0.2)
        st.plotly_chart(fig, use_container_width=True)

st.header("🕸️ Link Analysis Network")
with st.spinner("Generating interactive network graph..."):
    graph_df = display_df if search_query else enriched_df
    network_fig = generate_network_graph(graph_df)
    if network_fig:
        st.plotly_chart(network_fig, use_container_width=True)
    else:
        st.warning("Could not generate a network graph. The current selection may not contain enough interconnected parties.")

st.sidebar.header("⬇️ Generate Report")
if not display_df.empty:
    st.sidebar.download_button(
        label="Download Evidence Log as CSV", data=display_df.to_csv(index=False).encode('utf-8'),
        file_name=f"report_{search_query[:10] if search_query else 'high_threat'}.csv", mime="text/csv"
    )

st.sidebar.info("This prototype was built for the NIA Hackathon to demonstrate the power of AI in forensic analysis.")