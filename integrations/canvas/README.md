# Canvas integration (V1.0) — requires institutional authorization

Guide section 17. Nothing in this folder runs yet. Streamlit alone is **not**
a secure LTI integration.

## Prerequisites (institution)
- Canvas sandbox course; administrator-issued LTI 1.3 developer key.
- Approved identity management, privacy review and content governance.

## Planned components
- FastAPI gateway: OIDC login initiation, launch endpoint, JWKS endpoint.
- Validation: signed id_token (platform JWKS), `nonce` and `state`,
  `deployment_id`, issuer/audience, course and role claims.
- Course-navigation placement "AI Course Tutor".
- Scoped Canvas API token to sync approved course files only.
- Canvas remains the system of record for courses, assignments and grades.

## Tests before pilot
- Isolation between users and between courses.
- Replay (nonce reuse) and forged-token rejection.
- Role mapping (student / instructor).
