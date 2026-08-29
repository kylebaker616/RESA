# F01 fresh-process restore report

No-op integrated chassis. Fresh process continues from model parameters
+ current input + canonical snapshot only.

- Status: `PASS`
- Device / dtype: `cpu` / `float32`
- Model: `tiny-gpt2-chassis` seed `0`
- Parent pid / worker pid: `5366` / `5368`
- Parent state hash: `d19932708a269c01a9c663938d6ff7560611d70cba695bc57fa6a6e614a42e8a`
- Child state hash: `f2f4bf60619a1ffaf13764c517a38c8316551be9ac9dde0abc8ed22f6c3c1b1c`
- Restored state hash: `f2f4bf60619a1ffaf13764c517a38c8316551be9ac9dde0abc8ed22f6c3c1b1c`
- Logits max abs diff: `0.0` (atol `1e-05`)
- Sanitation: `True` destroyed `['P', 'W', 'past_key_values', 'token_history', 'workspace', 'write_proposal']`
- Hidden-carrier scan: `PASS` undeclared `[]`
- Logical state bytes: `0`
- Serialized state bytes: `297`
- Wall time (s): `2.338494`
- Accelerator time (s): `0.0`
- Charged cost (USD): `0.0`
- Backbone checksum: `b3c443e8075eab36d2ab278f91d76315008609a4a02c05275c04dc9f10a37603`
- Parameter counts: `{'trainable': 0, 'frozen': 3792, 'total': 3792}`
- Module variants: `{'memory_interface': 'noop', 'episodic': 'noop', 'router': 'noop', 'consolidator': 'noop', 'context': 'noop', 'governance': 'noop', 'metadata': 'noop', 'admission': 'noop', 'retention': 'noop', 'fast_plastic': 'noop'}`

Declared numeric tolerance: logits max abs `1e-5`, rtol `0`.
All 16 optional E/S/F/R_state combinations round-tripped; see `state_census.json`.

Whole-state neutralize / wrong-donor / sham plumbing hashes:

- donor A: `994c8ca4c60faa69c2ee112981ab982f34667fbaea6b355d0e481ec773314ceb`
- donor B: `c9c121c360cdaacf1b401681f94ec450af6fc72739508832878659387eb4fdeb`
- neutralize: `ecc0504958479128a8019425d9ef9ec813256e741e28c361b4121805d60755ed`
- wrong-donor: `f3c17c0eda580a0d1fe33838d7c8d3b4f8eda15b924e84dbb7a4dbcadd2e0caf`
- sham: `26d9ebc287740735e28a595f45ffd9842fd1c44f54f841e53673e3027b53f9fa`
- E component swap: `32507708876f0eb68e1c399bebcf85ef175c6c5a02ff05b77c7b4e1582fb89d0`
- slot swap 0/1: `3be8fa2cee643777ad093abbe302f2417bed8db7c624e4c12ed44fd95ba63861`

Snapshot tensors (`*.pt`, `*.safetensors`) are local evidence and are gitignored.
