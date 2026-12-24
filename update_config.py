import json

with open('config.json', 'r') as f:
    cfg = json.load(f)

all_tickers = cfg.get('watchlist', [])
unique = list(dict.fromkeys(all_tickers))

print(f'Current unique tickers: {len(unique)}')

new_tickers = [
    'NOC', 'RTX', 'KTOS', 'AIR', 'TXT', 'HXL', 'CAE', 'SPR',
    'ASTS', 'BKSY', 'PL', 'LLAP', 'MNTS', 'RDW', 'SIDU',
    'ARM', 'WDC', 'STX', 'COHR', 'IPGP', 'ENTG', 'MKSI', 'ONTO', 'CAMT',
    'CRWD', 'NET', 'MNDT', 'S', 'ESTC', 'CFLT', 'GTLB', 'HCP', 'IOT', 'APP', 'DUOL',
    'NNE', 'UEC', 'NXE', 'DNN', 'FLR', 'JKS', 'CSIQ', 'BE', 'PLUG',
    'VRNA', 'ARGX', 'GEN', 'INSM', 'PCVX', 'RARE', 'BBIO',
    'BLBD', 'PSNY', 'QS', 'CHPT', 'EVGO', 'BLNK'
]

current_set = set(unique)
candidates = [t for t in new_tickers if t not in current_set]

print(f'Adding {len(candidates)} new tickers:')
for t in candidates:
    print(f'  - {t}')

unique.extend(candidates)
print(f'New total: {len(unique)}')

cfg['watchlist'] = unique
with open('config.json', 'w') as f:
    json.dump(cfg, f, indent=2)
print('Updated config.json')
