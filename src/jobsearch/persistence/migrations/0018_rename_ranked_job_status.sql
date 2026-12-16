-- 'ranked' was set when a job passed the hard filters, not when it was scored
-- (the rank stage rewrites job_scores on every run). Rename to say what it means.
UPDATE jobs SET status = 'passed_filters' WHERE status = 'ranked';
