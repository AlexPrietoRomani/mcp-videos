-- 0004_voice_metadata_and_brief.sql
-- Metadatos de casting para voces y brief creativo de proyecto (Fase 8, SF8.1).
-- Esta migración añade género/acento/etiquetas de estilo a `voices` para
-- filtrar el casting por perfil vocal y persiste el VideoBrief serializado
-- en `projects.brief_json`, conforme a docs/db/diseno_db.md (migración 0004).

ALTER TABLE voices ADD COLUMN gender TEXT NOT NULL DEFAULT 'neutral'
    CHECK (gender IN ('female', 'male', 'neutral'));

ALTER TABLE voices ADD COLUMN accent TEXT NOT NULL DEFAULT '';

ALTER TABLE voices ADD COLUMN style_tags TEXT NOT NULL DEFAULT '[]';

ALTER TABLE projects ADD COLUMN brief_json TEXT;
