-- 0005_script_plan_and_approval.sql
-- Plan de guion por beats y puerta de aprobación previa al audio (Fase 9, SF9.1).
-- Persiste el ScriptPlan serializado en `projects.script_json` y el flag
-- `projects.script_approved` (0|1), conforme a docs/db/diseno_db.md (mig. 0005).

ALTER TABLE projects ADD COLUMN script_json TEXT;

ALTER TABLE projects ADD COLUMN script_approved INTEGER NOT NULL DEFAULT 0
    CHECK (script_approved IN (0, 1));
