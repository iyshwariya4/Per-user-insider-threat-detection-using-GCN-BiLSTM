import pandas as pd
import numpy as np
import os
import glob
from tqdm import tqdm
from multiprocessing import Pool

# --- CONFIGURATION ---
MAX_CORES = 16 
CHUNK_SIZE = 150000 # Larger chunks for 170GB RAM
OUTPUT_FILE = 'encoded_full_54_features_AUTHOR.csv'

# Author's Categorical Mapping (Equation 1)
ACTIVITY_MAPPING = {
    'logon': 0, 'logoff': 1, 'email': 2, 'http': 3,
    'file open': 4, 'file write': 5, 'connect': 6, 'disconnect': 7,
    'file copy': 4, 'file delete': 4, 'send': 2, 'view': 2, 'www visit': 3
}

# Author's Intent Keywords (f21-f40)
KEYWORDS = ['resume', 'salary', 'jobs', 'vacancy', 'recruit', 'interview', 
            'quit', 'resign', 'unhappy', 'keylogger', 'stealth', 'tor', 
            'vpn', 'leak', 'competitor', 'hacker', 'password', 'crack']

# --- 1. TEMPORAL ORGANIZATIONAL HASHING ---
print("📦 Building Temporal LDAP Hash Maps (Author's Method)...")
LDAP_MAP = {} 
ldap_files = sorted(glob.glob('r6.2/LDAP/*.csv'))
for f in ldap_files:
    month = os.path.basename(f).replace('.csv', '')
    temp_head = pd.read_csv(f, nrows=0)
    dept_col = 'team' if 'team' in temp_head.columns else 'unit'
    ld_df = pd.read_csv(f, usecols=['user_id', 'supervisor', dept_col])
    for row in ld_df.itertuples(index=False):
        # Normalize all IDs to lower-case to prevent "Dead f0"
        LDAP_MAP[(month, str(row[0]).lower())] = {'sup': str(row[1]).lower(), 'dept': str(row[2]).lower()}

print("📦 Mapping Temporal Assigned PCs (Robust)...")
logon_init = pd.read_csv('r6.2/logon.csv', usecols=['date', 'user', 'pc', 'activity'])
logon_init['month'] = pd.to_datetime(logon_init['date']).dt.strftime('%Y-%m')
# Force lower-case for cross-file matching
ASSIGNED_PCS = logon_init[logon_init['activity'] == 'Logon'].groupby(['month', 'user'])['pc'].first().to_dict()
ASSIGNED_PCS = {(m, u.lower()): p.lower() for (m, u), p in ASSIGNED_PCS.items()}
del logon_init

# --- 2. AUTHOR'S FEATURE EXTRACTION LOGIC ---
def process_chunk_author(chunk, log_type):
    results = []
    for row in chunk.itertuples(index=False):
        feat = np.zeros(54, dtype=np.float32)
        dt = pd.to_datetime(row.date)
        m_key, user, pc = dt.strftime('%Y-%m'), str(row.user).lower(), str(row.pc).lower()
        
        # f0-f1: Context (Fixed for Case-Sensitivity)
        meta = LDAP_MAP.get((m_key, user), {})
        sup_id = meta.get('sup')
        feat[0] = 1.0 if pc == ASSIGNED_PCS.get((m_key, sup_id)) else 0.0
        feat[1] = 1.0 if pc == ASSIGNED_PCS.get((m_key, user)) else 0.0
        feat[2] = 1.0 if (dt.hour < 9 or dt.hour >= 17) else 0.0
        feat[3] = 1.0 if dt.weekday() >= 5 else 0.0

        # f4-f20: Activity Metadata (Robust Mapping)
        act_raw = str(row.activity).lower()
        if log_type == 'file':
            if 'open' in act_raw: feat[4] = 1.0
            if 'write' in act_raw: feat[5] = 1.0
            if 'copy' in act_raw: feat[6] = 1.0
            if 'delete' in act_raw: feat[7] = 1.0
            if getattr(row, 'to_removable_media', False): feat[8] = 1.0
            ext = str(getattr(row, 'filename', '')).lower().split('.')[-1]
            if ext in ['zip', 'rar']: feat[10] = 1.0
            elif ext in ['jpg', 'png']: feat[11] = 1.0
            elif ext in ['doc', 'pdf']: feat[12] = 1.0
            elif ext in ['exe']: feat[14] = 1.0
        elif log_type == 'email':
            feat[18] = float(getattr(row, 'size', 0)) / 1048576.0 # MB
            recips = str(getattr(row, 'to', '')).lower().split(';')
            feat[20] = sum(1 for r in recips if '@dtaa.com' not in r)
        elif log_type == 'device':
            if 'connect' in act_raw: feat[15] = 1.0
            if 'disconnect' in act_raw: feat[16] = 1.0

        # f21-f40: Keyword Intent (Full Scan)
        content = str(getattr(row, 'content', '')).lower()
        for i, word in enumerate(KEYWORDS):
            if word in content: feat[21 + i] = 1.0

        # f51-f53: Intensity (Author's extra temporal signal)
        feat[51] = 1.0 if (dt.hour >= 22 or dt.hour <= 4) else 0.0 # Late Night

        act_code = int(ACTIVITY_MAPPING.get(act_raw, 2) * 24 + dt.hour)
        results.append([user, row.date, act_code] + feat.tolist())
    
    return pd.DataFrame(results, columns=['user', 'date', 'activity_code'] + [f'f{i}' for i in range(54)])

# --- 3. EXECUTION WITH FULL PROGRESS BAR ---
def run_phase1_author():
    tasks = [('r6.2/logon.csv', 'logon'), ('r6.2/file.csv', 'file'), 
             ('r6.2/device.csv', 'device'), ('r6.2/email.csv', 'email'), ('r6.2/http.csv', 'http')]
    
    # Calculate exact workload
    total_rows = sum(int(os.popen(f'wc -l < {t[0]}').read()) - 1 for t in tasks)
    pbar = tqdm(total=total_rows, desc="Total Author Progress")
    header = True

    for path, ltype in tasks:
        reader = pd.read_csv(path, chunksize=CHUNK_SIZE)
        for chunk in reader:
            step = len(chunk) // MAX_CORES + 1
            subchunks = [chunk.iloc[j:j+step].copy() for j in range(0, len(chunk), step)]
            with Pool(MAX_CORES) as pool:
                dfs = pool.starmap(process_chunk_author, [(sc, ltype) for sc in subchunks])
            pd.concat(dfs, ignore_index=True).to_csv(OUTPUT_FILE, mode='a', index=False, header=header)
            header = False
            pbar.update(len(chunk))
    pbar.close()

if __name__ == "__main__":
    run_phase1_author()
