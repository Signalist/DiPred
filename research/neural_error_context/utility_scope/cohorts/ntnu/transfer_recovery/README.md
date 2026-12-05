# Registered NTNU transfer recovery

The precommitted NTNU model/data binding is `07649f086b95becece5faf1a3be562f27622548112e77b559b782183786598eb` in commit `f1611c24`. The task is to deliver the eight pre-registered initial acquisitions to the frozen scorer. Untyped temporaries and correct-size compressed fragments remain recoverable partial transfers until an entire member passes its publisher ZIP CRC and uncompressed byte count. `state.json` records each component separately. A retrieval failure produces no MSE, zero, coverage exclusion or alternative file.

`diagnosis.log` and `public_status.log` record HTTP response status without storing signed object locations. On December 5 at 23:18 UTC, the DataverseNO Azure application gateway returned HTTP 403 before the object redirect, for file downloads, the public README, and study metadata alike. No `Retry-After` duration, object-service signature error or file-specific permission response was observed. This evidence establishes where access failed. It does not establish why the gateway declined the requests. The independent registration had verified the CC0 collection and nonrestricted file statuses directly from the publisher earlier in the session. The temporary storage from the simultaneous staggered downloader is kept distinct from the official complete member paths.

`recover.py` verifies the complete model/data binding before every invocation. It obtains a current public download redirect from the published Dataverse Data Access API, then reads only the two registered ZIP members via the returned HTTPS object location. A single session uses a sequential range stream, retaining existing 4 MiB fragments for verification. New blocks cover up to 16 MiB per object-storage request. Expiration can trigger an ordinary new publisher redirect. Credential-requiring object errors stop the transfer. Gateway/availability errors cause exponential backoff using the original authorized endpoint and archive selection. The script preserves partial files if the access failure persists. The source publisher documents programmatic access through its standard API. [DataverseNO API](https://info.dataverse.no/deposit/api/)

```bash
source ../../../../setup.sh
export PYTHONPATH="$PWD/../..:$PYTHONPATH"
python -u recover.py --status
python -u recover.py --attempts 4 --initial-delay 90
```

After all 16 U/V members pass their checks, issue the original `reverse_observer/fresh_score.py ntnu` with its frozen code and dependencies. Register post-score coverage from `ntnu_cache.json`. Use `ntnu_point.csv.gz` and `ntnu_probability.csv.gz` only after their writers have completed their atomic replacements. Venue, time coordinates, sampling frequency, transforms and missing-data handling remain fixed by the pre-outcome registration.
