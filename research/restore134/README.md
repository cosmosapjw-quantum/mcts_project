# MQFT RESTORE134 final canonical release

The 121 original output obligations are canonically integrated under RESTORE69 and the immutable R130 correction. The corrected artifact phase is closed; original physical criteria and unresolved routes remain explicit.

- [Open the atlas](deliverable/index.html)
- [Korean result and evidence](RESULTS_KO.md)
- [Scientific scope and reopen conditions](SCIENTIFIC_CLOSURE_KO.md)
- [Current DAG](DAG.json)
- [Actual backup-only restoration](RESTORE134.json)
- [Restore commands and scope](RESTORE_GUIDE134.md)

From a repository checkout:

~~~bash
python3 research/restore134/verify134.py
python3 research/restore134/deliverable/verify_atlas.py
python3 -m http.server 8765 --bind 127.0.0.1 --directory research/restore134/deliverable
~~~

Then open http://127.0.0.1:8765/ in a browser. The atlas also opens directly from its index.html; catalog filtering uses embedded local data and no CDN.

The first command checks the sealed release files and explicit scope invariants. The second checks the self-contained atlas. These checks do not rerun every historical scientific experiment. The executed R133 numerical replay, immutable original audit and fresh replay receipt are preserved separately.

To repeat a backup-only drill, follow RESTORE_GUIDE134.md and select a new empty destination. After the final backup relocation the R133 base is the prior_snapshot inside the R134 snapshot. Set MQFT_RESTORE134_BASE_SNAPSHOT and MQFT_RESTORE134_DRILL_ROOT explicitly as documented. R134 extension is a separate step after restoring R133.

Publication, backup, cleanup and current-pointer identities are postcommit records, stored with the verified snapshot and stage receipts rather than embedding a self-referential commit hash in this release.
