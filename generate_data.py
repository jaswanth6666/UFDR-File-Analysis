import pandas as pd
from faker import Faker
import random
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
import zipfile

# --- CONFIGURATION ---
NUM_CONTACTS = 25
NUM_MESSAGES = 800
NUM_CALLS = 150
SUSPICIOUS_KEYWORDS = ['parcel', 'meeting', 'samaan', 'payment', 'delivery', 'weapon', 'attack', 'shipment', 'guest']
LOCATIONS = ['Gaffar Market, Delhi', 'Srinagar downtown', 'Hyderabad old city', 'a warehouse in Mumbai', 'Dubai', 'Sharjah']
UPI_IDS = ['handler77@ybl', 'bigtrader@okaxis', 'safehouse@icici', 'newasset@paytm', 'rizwan.khan@okhdfc']
CRYPTO_WALLETS = ['1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa', '0x1f9090aaE28b8a3dCeaDf281B0F12828e676c326']
VEHICLE_NUMBERS = ['DL 10 C 1234', 'MH 01 F 5678', 'JK 01 A 9876']
SUSPICIOUS_ALIASES = ['Handler', 'Asset', 'Logistics Lead', 'K-Source', 'Dubai Connect']

# --- Data Generation Functions ---
def create_contacts(fake):
    contacts = []
    for i in range(NUM_CONTACTS):
        if random.random() < 0.7: name, alias = fake.name(), None
        else: name, alias = fake.name(), random.choice(SUSPICIOUS_ALIASES)
        if random.random() < 0.7: phone_number = fake.phone_number()
        else: prefix = random.choice(['+92 ', '+971 ', '+1 ', '+44 ']); phone_number = prefix + fake.msisdn()[3:]
        contacts.append({'name': name, 'phone_number': phone_number, 'alias': alias})
    return pd.DataFrame(contacts)

def create_story_message(contacts_df):
    sender_row = contacts_df.sample(1).iloc[0]; receiver_row = contacts_df.sample(1).iloc[0]
    while sender_row['phone_number'] == receiver_row['phone_number']: receiver_row = contacts_df.sample(1).iloc[0]
    sender_name = sender_row['alias'] if pd.notna(sender_row['alias']) else sender_row['name'].split()[0]
    receiver_name = receiver_row['alias'] if pd.notna(receiver_row['alias']) else receiver_row['name'].split()[0]
    story_templates = [f"The {random.choice(SUSPICIOUS_KEYWORDS)} is ready...", f"Confirming the {random.choice(SUSPICIOUS_KEYWORDS)}. UPI: {random.choice(UPI_IDS)}.", f"The asset will arrive in a {random.choice(VEHICLE_NUMBERS)}.", f"{sender_name} to {receiver_name}: The meeting is fixed.", f"Use this crypto wallet: {random.choice(CRYPTO_WALLETS)}"]
    return {'sender_phone': sender_row['phone_number'], 'receiver_phone': receiver_row['phone_number'], 'message_text': random.choice(story_templates)}

def create_chats(contacts_df, fake):
    phone_numbers = contacts_df['phone_number'].tolist(); chats = []
    for _ in range(NUM_MESSAGES):
        if random.random() < 0.35: message_data = create_story_message(contacts_df)
        else: sender, receiver = random.sample(phone_numbers, 2); message_data = { 'sender_phone': sender, 'receiver_phone': receiver, 'message_text': fake.sentence(nb_words=random.randint(5, 15)) }
        message_data['timestamp'] = fake.date_time_between(start_date='-60d', end_date='now')
        chats.append(message_data)
    return pd.DataFrame(chats)

def create_calls(contacts_df, fake):
    phone_numbers = contacts_df['phone_number'].tolist(); calls = []
    for _ in range(NUM_CALLS):
        caller, receiver = random.sample(phone_numbers, 2)
        calls.append({'caller_phone': caller, 'receiver_phone': receiver, 'timestamp': fake.date_time_between(start_date='-60d', end_date='now'), 'duration_seconds': random.randint(10, 1800)})
    return pd.DataFrame(calls)

# --- XML and UFDR Generation ---
def create_report_xml(chats_df, calls_df):
    root = ET.Element('ForensicReport')
    chats_element = ET.SubElement(root, 'Chats')
    for _, row in chats_df.iterrows():
        message = ET.SubElement(chats_element, 'Message')
        ET.SubElement(message, 'Timestamp').text = str(row['timestamp']); ET.SubElement(message, 'Sender').text = str(row['sender_phone']); ET.SubElement(message, 'Receiver').text = str(row['receiver_phone']); ET.SubElement(message, 'Content').text = str(row['message_text'])
    calls_element = ET.SubElement(root, 'Calls')
    for _, row in calls_df.iterrows():
        call = ET.SubElement(calls_element, 'Call')
        ET.SubElement(call, 'Timestamp').text = str(row['timestamp']); ET.SubElement(call, 'Caller').text = str(row['caller_phone']); ET.SubElement(call, 'Receiver').text = str(row['receiver_phone']); ET.SubElement(call, 'Duration').text = str(row['duration_seconds'])
    xml_str = ET.tostring(root, 'utf-8')
    parsed_str = minidom.parseString(xml_str)
    return parsed_str.toprettyxml(indent="  ")

def main():
    print("Starting high-fidelity UFDR simulation...")
    if not os.path.exists('simulation_output'): os.makedirs('simulation_output')
    fake = Faker('en_US')
    contacts_df = create_contacts(fake); chats_df = create_chats(contacts_df, fake); calls_df = create_calls(contacts_df, fake)
    contacts_path = 'simulation_output/contacts.csv'
    contacts_df.to_csv(contacts_path, index=False, encoding='utf-8')
    print(f"✅ Generated {len(contacts_df)} contacts -> {contacts_path}")
    xml_content = create_report_xml(chats_df, calls_df)
    report_path = 'simulation_output/report.xml'
    with open(report_path, 'w', encoding='utf-8') as f: f.write(xml_content)
    print(f"✅ Generated XML report -> {report_path}")
    ufdr_path = 'Case-File-001.ufdr'
    with zipfile.ZipFile(ufdr_path, 'w') as zf:
        zf.write(report_path, arcname='report.xml'); zf.write(contacts_path, arcname='contacts.csv')
    print(f"\n✅ SUCCESS! Your simulated forensic report is ready: {ufdr_path}")

if __name__ == '__main__':
    main()