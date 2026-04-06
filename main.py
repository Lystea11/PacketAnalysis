import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Column headers (UNSW-NB15 dataset) ---
cols = [
    'srcip','sport','dstip','dsport','proto','state','dur','sbytes','dbytes','sttl','dttl',
    'sloss','dloss','service','Sload','Dload','Spkts','Dpkts','swin','dwin','stcpb','dtcpb',
    'smeansz','dmeansz','trans_depth','res_bdy_len','Sjit','Djit','Stime','Ltime','Sintpkt',
    'Dintpkt','tcprtt','synack','ackdat','is_sm_ips_ports','ct_state_ttl','ct_flw_http_mthd',
    'is_ftp_login','ct_ftp_cmd','ct_srv_src','ct_srv_dst','ct_dst_ltm','ct_src_ltm',
    'ct_src_dport_ltm','ct_dst_sport_ltm','ct_dst_src_ltm','attack_cat','label'
]

# --- Load CSV ---
df = pd.read_csv(os.path.join(BASE_DIR, "data", "UNSW-NB15_1.csv"), names=cols, low_memory=False)

# --- Clean numeric columns ---
df['Spkts'] = pd.to_numeric(df['Spkts'], errors='coerce')
df['Dpkts'] = pd.to_numeric(df['Dpkts'], errors='coerce')

# --- Outgoing traffic (source side) ---
outgoing = (
    df.groupby(['srcip', 'sport', 'proto'], as_index=False)['Spkts']
    .sum()
    .rename(columns={'srcip': 'ip', 'sport': 'port', 'Spkts': 'packets_out'})
)

# --- Incoming traffic (destination side) ---
incoming = (
    df.groupby(['dstip', 'dsport', 'proto'], as_index=False)['Dpkts']
    .sum()
    .rename(columns={'dstip': 'ip', 'dsport': 'port', 'Dpkts': 'packets_in'})
)

# --- Merge both ---
summary = pd.merge(outgoing, incoming, on=['ip', 'port', 'proto'], how='outer').fillna(0)
summary['total_packets'] = summary['packets_in'] + summary['packets_out']

# --- Sort by total packet volume ---
summary = summary.sort_values('total_packets', ascending=False)

# --- Print top 20 active IP-port-protocol combos ---
print(summary.head(20))

# Optional: save results
# summary.to_csv("ip_port_protocol_packet_summary.csv", index=False)

# --- Bonus: aggregate per IP and protocol only ---
ip_proto_summary = (
    summary.groupby(['ip', 'proto'], as_index=False)[['packets_in', 'packets_out', 'total_packets']].sum()
    .sort_values('total_packets', ascending=False)
)
print("\nTop IPs by total traffic per protocol:\n")
print(ip_proto_summary.head(20))
