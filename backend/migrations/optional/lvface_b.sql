-- Run as the owner once, immediately after 001_gallery.sql in a fresh database.
DO $$
BEGIN
    LOCK TABLE gallery, people, photos, templates, write_receipts IN ACCESS EXCLUSIVE MODE;
    UPDATE gallery SET pipeline_id = 'retina-r50-lvface-b-glint360k-v1'
    WHERE id = 1 AND pipeline_id = 'retina-r50-arc-ir100-v1' AND revision = 0
      AND NOT EXISTS (SELECT 1 FROM people)
      AND NOT EXISTS (SELECT 1 FROM photos)
      AND NOT EXISTS (SELECT 1 FROM templates)
      AND NOT EXISTS (SELECT 1 FROM write_receipts);
    IF NOT FOUND THEN
        RAISE EXCEPTION 'LVFace-B requires a new, unused gallery after migration 001';
    END IF;
END $$;
