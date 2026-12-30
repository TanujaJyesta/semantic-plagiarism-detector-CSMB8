-- Run this once in your Supabase SQL Editor to create the cloud history table.
-- No uploaded document bodies or full extracted webpage contents are stored.

create table if not exists public.analysis_history (
    id bigserial primary key,
    owner_id text not null,
    analysis_uuid text,
    document_sha256 text,
    filename text not null,
    reference_filename text,
    status text not null default 'completed',
    overall_similarity double precision not null default 0.0,
    detection_method text not null default 'hybrid_minilm',
    overall_risk text not null default 'no_strong_evidence',
    matched_source_count integer not null default 0,
    record_json jsonb not null,
    created_at timestamptz not null default now()
);

create index if not exists idx_analysis_history_owner_created
    on public.analysis_history (owner_id, created_at desc);

alter table public.analysis_history enable row level security;

-- Restrict direct anon access; backend service key enforces owner_id scoping.
create policy "deny_direct_anon_access"
    on public.analysis_history
    for all
    using (false);
