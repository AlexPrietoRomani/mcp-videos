-- 0003_provenance_and_scene_hash.sql
-- Procedencia de alineacion/sintesis y huella de escena (Fase 7, SF7.1).

ALTER TABLE word_timestamps ADD COLUMN source TEXT NOT NULL DEFAULT 'interpolated'
    CHECK (source IN ('provider', 'tts_boundary', 'whisper', 'interpolated'));

ALTER TABLE dialogue_lines ADD COLUMN engine_actual TEXT;

ALTER TABLE dialogue_lines ADD COLUMN fallback_reason TEXT;

ALTER TABLE scenes ADD COLUMN html_sha256 TEXT;
