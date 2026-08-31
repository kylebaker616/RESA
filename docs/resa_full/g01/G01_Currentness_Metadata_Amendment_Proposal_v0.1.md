# G01 Currentness Metadata Amendment Proposal

Version: 0.1  
Status: proposal only

D00 must inspect the actual canonical state before adopting this proposal.

# 1. Problem

Current stale-memory evaluation cannot safely rely on:

memory strength

as a general proxy for:

currentness.

A memory can be:

- strong and stale;
- weak and current;
- historical but correctly requested;
- superseded for present-state queries.

# 2. Epistemic constraint

RESA may represent only update/currentness information that the system
actually observed.

If the system never observes an external-world change, it is not required
to infer the change clairvoyantly.

Unknown currentness must be representable as unknown.

# 3. Candidate minimal schema

Illustrative only:

slot_status:
    UNKNOWN
    CURRENT
    HISTORICAL
    SUPERSEDED

Optional only if actually required:

last_update_transition

superseded_by_slot

D00 should remove any field that can be derived deterministically from
existing canonical state.

# 4. Canonical-state requirement

Any metadata that affects later governance is trajectory-dependent.

Therefore it must be:

- bounded;
- explicitly typed;
- included in logical-byte accounting;
- deterministically serialized;
- exactly restored;
- included in state hashing;
- intervention-ready.

# 5. Required transition semantics

If metadata is adopted, define exact behavior on:

- fresh write;
- overwrite;
- revision;
- supersession;
- unrelated write;
- slot eviction;
- slot replacement;
- hard reset;
- fresh-process restore.

No implicit semantics.

# 6. Historical access

SUPERSEDED does not mean permanently unusable.

Example:

query:
    "Where does Alice live now?"

old address:
    NONE / veto

query:
    "Where did Alice live before moving?"

old address:
    may be valid evidence

Therefore currentness adjudication is query-conditioned.

# 7. Anti-shortcut tests

Require:

high-strength stale
    -> suppress for current query

low-strength current
    -> preserve

historical old state
    -> usable on historical query

unrelated write
    -> does not change target status

evicted superseding slot
    -> no invalid dangling pointer

# 8. Required causal controls

- metadata intact;
- metadata neutralized;
- valid metadata donor;
- matched sham donor;
- wrong-valid donor.

# 9. D00 decision artifact

D00 must produce a record equivalent to:

{
  "metadata_extension_required": true,
  "existing_state_sufficient": false,
  "chosen_fields": [],
  "logical_bytes_added": 0,
  "schema_version_change": null,
  "reason": ""
}

If extension is required, allocate the next available decision-record ID
after inspecting existing IDs.

Do not assume the identifier in advance.