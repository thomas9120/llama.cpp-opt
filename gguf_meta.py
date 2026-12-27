import struct, sys, re
from collections import defaultdict

path = sys.argv[1]
f = open(path, 'rb')
def read(n): return f.read(n)
def u8(): return read(1)[0]
def u16(): return struct.unpack('<H', read(2))[0]
def i16(): return struct.unpack('<h', read(2))[0]
def u32(): return struct.unpack('<I', read(4))[0]
def i32(): return struct.unpack('<i', read(4))[0]
def u64(): return struct.unpack('<Q', read(8))[0]
def i64(): return struct.unpack('<q', read(8))[0]
def f32(): return struct.unpack('<f', read(4))[0]
def string():
    n = u64(); return read(n).decode('utf-8', 'replace')
GGML_TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',4:'Q4_2',5:'Q4_3',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_XS',21:'IQ3_S',22:'F16',23:'BF16',24:'Q4_NF4',25:'Q4_6',26:'Q5_NF4',27:'Q6_K',28:'F32',29:'F16',30:'BF16',31:'Q4_K_S',32:'Q4_K_M',33:'Q5_K_S',34:'Q5_K_M',35:'Q6_K_S',36:'Q6_K_M',37:'Q8_K_S',38:'Q8_K_M',39:'F32',40:'F16',41:'BF16',42:'Q8_0',43:'Q5_0',44:'Q6_0',45:'Q4_0',46:'Q4_1',47:'Q4_2',48:'Q4_3',49:'Q5_0',50:'Q5_1',51:'Q8_0',52:'Q2_K',53:'Q3_K',54:'Q4_K',55:'Q5_K',56:'Q6_K',57:'Q8_K',58:'Q4_1',59:'Q5_0',60:'Q8_0',61:'Q4_0',62:'Q4_1',63:'Q4_2',64:'Q4_3',65:'Q5_0',66:'Q5_1',67:'Q8_0',68:'Q4_NF4',69:'Q5_NF4',70:'Q6_K',71:'Q2_K',72:'Q3_K',73:'Q4_K',74:'Q5_K',75:'Q6_K',76:'Q8_K',77:'Q4_1',78:'Q5_0',79:'Q8_0',80:'IQ2_XXS',81:'IQ2_XS',82:'IQ3_XXS',83:'IQ1_S',84:'IQ4_XS',85:'IQ3_S',86:'F32',87:'F16',88:'BF16',89:'MXFP4',90:'NVFP4',91:'Q4_0',92:'Q4_1',93:'Q5_0',94:'Q5_1',95:'Q8_0',96:'Q4_2',97:'Q4_3'}
def val(t):
    if t==0: return u8()
    if t==1: return read(1)[0] - 128
    if t==2: return u16()
    if t==3: return i16()
    if t==4: return u32()
    if t==5: return i32()
    if t==6: return f32()
    if t==7: return read(1)[0]==1
    if t==8: return string()
    if t==9:
        et = u32(); n = u64()
        return [val(et) for _ in range(n)]
    if t==10: return u64()
    if t==11: return i64()
    if t==12: return struct.unpack('<d', read(8))[0]
    raise ValueError('meta type %d' % t)

magic = read(4); version = u32(); n_tensors = u64(); n_kv = u64()
print(magic, 'version', version, 'tensors', n_tensors, 'kvs', n_kv)
for _ in range(n_kv):
    k = string(); t = u32(); v = val(t)
    if isinstance(v, list) and len(v) > 16: v = v[:16] + ['...(%d total)' % len(v)]
    print('KV', k, '=', v)
print('--- tensor patterns ---')
pats = defaultdict(list)
for _ in range(n_tensors):
    name = string(); nd = u32(); dims = [u64() for _ in range(nd)]; tt = u32(); off = u64()
    pats[re.sub(r'-\d+$', '', name)].append((name, dims, tt))
for pat, lst in sorted(pats.items()):
    ex = lst[0]
    print(pat, 'count=', len(lst), 'ex:', ex[0], 'dims=', ex[1], 'type=', GGML_TYPES.get(ex[2], ex[2]))
