# The Final generate_data.py
import pandas as pd
from faker import Faker
import random
import os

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

def create_contacts(fake):
    contacts = []
    for i in range(NUM_CONTACTS):
        if random.random() < 0.7:
            name = fake.name()
            alias = None
        else:
            name = fake.name()
            alias = random.choice(SUSPICIOUS_ALIASES)
        
        if random.random() < 0.7:
            phone_number = fake.phone_number()
        else:
            prefix = random.choice(['+92 ', '+971 ', '+1 ', '+44 '])
            phone_number = prefix + fake.msisdn()[3:]
            
        contacts.append({'name': name, 'phone_number': phone_number, 'alias': alias})
    return pd.DataFrame(contacts)

def create_story_message(contacts_df):
    sender_row = contacts_df.sample(1).iloc[0]
    receiver_row = contacts_df.sample(1).iloc[0]
    
    while sender_row['phone_number'] == receiver_row['phone_number']:
        receiver_row = contacts_df.sample(1).iloc[0]

    sender_name = sender_row['alias'] if pd.notna(sender_row['alias']) else sender_row['name'].split()[0]
    receiver_name = receiver_row['alias'] if pd.notna(receiver_row['alias']) else receiver_row['name'].split()[0]

    story_templates = [
        f"The {random.choice(SUSPICIOUS_KEYWORDS)} is ready. We need to arrange the {random.choice(['delivery', 'pickup'])} from {random.choice(LOCATIONS)}.",
        f"Confirming the {random.choice(SUSPICIOUS_KEYWORDS)}. Please transfer the funds to UPI ID: {random.choice(UPI_IDS)}.",
        f"The asset will arrive in a {random.choice(VEHICLE_NUMBERS)}. Be ready.",
        f"{sender_name} to {receiver_name}: The meeting is fixed. The 'guest' will be there.",
        f"Use this crypto wallet for the next transaction, it's safer: {random.choice(CRYPTO_WALLETS)}",
    ]
    
    return {
        'sender_phone': sender_row['phone_number'],
        'receiver_phone': receiver_row['phone_number'],
        'message_text': random.choice(story_templates)
    }

def create_chats(contacts_df, fake):
    phone_numbers = contacts_df['phone_number'].tolist()
    chats = []
    
    for _ in range(NUM_MESSAGES):
        if random.random() < 0.35: # Increased probability of story messages
            message_data = create_story_message(contacts_df)
        else:
            sender, receiver = random.sample(phone_numbers, 2)
            message_data = { 'sender_phone': sender, 'receiver_phone': receiver, 'message_text': fake.sentence(nb_words=random.randint(5, 15)) }
        
        message_data['timestamp'] = fake.date_time_between(start_date='-60d', end_date='now')
        chats.append(message_data)
        
    return pd.DataFrame(chats)

def create_calls(contacts_df, fake):
    phone_numbers = contacts_df['phone_number'].tolist()
    calls = []
    
    for _ in range(NUM_CALLS):
        caller, receiver = random.sample(phone_numbers, 2)
        calls.append({
            'caller_phone': caller, 'receiver_phone': receiver,
            'timestamp': fake.date_time_between(start_date='-60d', end_date='now'),
            'duration_seconds': random.randint(10, 1800)
        })
        
    return pd.DataFrame(calls)

def main():
    if not os.path.exists('data'):
        os.makedirs('data')
        
    # Using 'en_US' locale is the most reliable way to prevent non-ASCII characters in names
    fake = Faker('en_US') 
    
    contacts_df = create_contacts(fake)
    contacts_df.to_csv('data/contacts.csv', index=False, encoding='utf-8')
    print(f"✅ Generated {len(contacts_df)} ASCII-safe contacts -> data/contacts.csv")
    
    chats_df = create_chats(contacts_df, fake)
    chats_df.to_csv('data/chats.csv', index=False, encoding='utf-8')
    print(f"✅ Generated {len(chats_df)} chat messages -> data/chats.csv")

    calls_df = create_calls(contacts_df, fake)
    calls_df.to_csv('data/calls.csv', index=False, encoding='utf-8')
    print(f"✅ Generated {len(calls_df)} call logs -> data/calls.csv")

    print("\nPhase 1 complete. Your new, clean dataset is ready!")

if __name__ == '__main__':
    main()