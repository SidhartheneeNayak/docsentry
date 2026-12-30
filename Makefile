POLICY := data/policies/icici_group_health_floater.pdf

.PHONY: install db ingest chunks data test lint eval-retrieval eval-e2e eval-offline serve worker demo

install:            ## install the package + dev tools + local embeddings
	pip install -e '.[dev,local-embeddings,tracing]'

db:                 ## create tables / extension
	docsentry db-init

ingest:             ## chunk + embed + index the sample policy
	docsentry ingest-policy $(POLICY) --slug icici-ghf --title "ICICI Lombard Group Health (Floater)"

chunks:             ## see how the policy is chunked
	docsentry chunks $(POLICY) --strategy structure

data:               ## regenerate the synthetic labelled claims
	docsentry gen-data

test:
	pytest -q

lint:
	ruff check docsentry tests

eval-retrieval:     ## chunking x search-mode ablation (no LLM needed)
	docsentry eval retrieval

eval-e2e:           ## full pipeline on 40 labelled claims (needs LLM_API_KEY)
	docsentry eval e2e

eval-offline:       ## same harness with the fake model (plumbing check, no key)
	LLM_PROVIDER=fake VERIFY_EXTERNAL=false docsentry eval e2e --out eval/reports/offline

serve:              ## API + review UI + in-process worker on :8000
	docsentry serve --with-worker

worker:
	docsentry worker

demo: db ingest     ## queue 6 sample claims; open the UI to watch them
	@for c in C001 C013 C018 C023 C032 C034; do \
	  start=$$(python -c "import json;print(next(json.loads(l)['policy_context']['policy_start_date'] for l in open('data/eval/ground_truth.jsonl') if json.loads(l)['claim_id']=='$$c'))"); \
	  docsentry run-claim data/eval/claims/$$c/*.pdf --policy-start $$start; \
	done
