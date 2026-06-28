import pandas as pd
from itertools import combinations

class AprioriMiner:
    def __init__(self):
        self.transactions=[]
        self.num_transactions=0

    def load_csv(self,path):
        data=pd.read_csv(path,encoding="ISO-8859-1")
        data=data[~data['Invoice'].astype(str).str.startswith('C')]
        data=data.dropna(subset=['Description'])
        data=data[data['Description'].str.strip()!='POSTAGE']
        self.transactions=(data.groupby('Invoice')['Description'].apply(set).tolist())
        self.num_transactions=len(self.transactions)
        uniqueitem=len({item for t in self.transactions for item in t})
        return self.num_transactions,uniqueitem

    def support(self,itemset):
        count=0
        for t in self.transactions:
            if itemset.issubset(t):
                count=count+1
        return count/self.num_transactions

    def run(self,min_support,min_confidence):
        if not self.transactions:
            raise ValueError("No transactions loaded. Call load_csv() first.")

        items=list({item for t in self.transactions for item in t})
        L1=[]
        for item in items:
            s=self.support({item})
            if s>=min_support:
                L1.append((frozenset([item]),s))

        frequent_itemsets=list(L1)
        current_L=[fs for fs,_ in L1]
        n=2
        while current_L:
            candidates=set()
            for i in range(len(current_L)):
                for j in range(i+1,len(current_L)):
                    c=current_L[i]|current_L[j]
                    if len(c)==n:
                        candidates.add(c)
            new_L=[]
            for c in candidates:
                sup=self.support(set(c))
                if sup>=min_support:
                    new_L.append((frozenset(c),sup))
            frequent_itemsets.extend(new_L)
            current_L=[fs for fs,_ in new_L]
            n=n+1

        rules=[]
        for itemset,sup in frequent_itemsets:
            if len(itemset)>1:
                for i in range(1,len(itemset)):
                    for ant in combinations(itemset,i):
                        ant=frozenset(ant)
                        con=itemset-ant
                        conf=sup/self.support(set(ant))
                        if conf>min_confidence:
                            lift=conf*self.support(set(con))
                            rules.append((ant,con,sup,conf,lift))
        return frequent_itemsets,rules


if __name__=="__main__":
    path=input("Enter CSV file path: ").strip()
    min_sup=input("Enter minimum support: ")
    min_conf=float(input("Enter minimum confidence: "))

    miner=AprioriMiner()
    n_t,n_i=miner.load_csv(path)
    print(f"\nLoaded {n_t:,} transactions  |  {n_i:,} unique items\n")

    frequent_itemsets,rules=miner.run(min_sup,min_conf)

    print("="*60)
    print(f"  FREQUENT ITEMSETS  (support >= {min_sup})")
    print("="*60)
    by_size={}
    for fs,sup in frequent_itemsets:
        by_size.setdefault(len(fs),[]).append((fs,sup))

    for size in sorted(by_size):
        print(f"\n  -- Size {size} --")
        for fs,sup in sorted(by_size[size],key=lambda x:x[1],reverse=True):
            print(f"    {set(fs)}")
            print(f"      support = {sup:.4f}  ({int(sup*miner.num_transactions)} transactions)")

    print("\n"+"="*60)
    print(f"  ASSOCIATION RULES  (confidence >= {min_conf})")
    print("="*60)
    for ant,con,sup,conf,lift in sorted(rules,key=lambda x:x[3],reverse=True):
        print(f"\n    {set(ant)}  ->  {set(con)}")
        print(f"      conf = {conf:.4f}   sup = {sup:.4f}   lift = {lift:.4f}")

    print(f"\n  Total: {len(frequent_itemsets)} itemsets,  {len(rules)} rules")
