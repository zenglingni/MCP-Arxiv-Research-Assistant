# 项目常用工程化命令入口
# 默认优先使用项目虚拟环境 .venv 中的 Python。
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: install install-dev test test-unit test-integration test-e2e test-security test-performance gate report hooks clean docker-build

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

# 全量测试 + 覆盖率 + 质量门禁（生成 reports/ 下全部报告）
test:
	bash scripts/run_tests.sh

# 分层快速执行（不触发覆盖率门槛，便于本地迭代）
test-unit:
	$(PYTHON) -m pytest -m unit --no-cov -q

test-integration:
	$(PYTHON) -m pytest -m integration --no-cov -q

test-e2e:
	$(PYTHON) -m pytest -m e2e --no-cov -q

test-security:
	$(PYTHON) -m pytest -m security --no-cov -q

test-performance:
	$(PYTHON) -m pytest -m performance --no-cov -q

gate:
	$(PYTHON) scripts/check_quality_gate.py

report:
	$(PYTHON) scripts/generate_test_report.py

# 启用仓库内置 Git 钩子：提交/推送前自动执行全量测试与质量门禁
hooks:
	chmod +x .githooks/pre-commit .githooks/pre-push scripts/run_tests.sh
	git config core.hooksPath .githooks

clean:
	rm -rf reports/htmlcov reports/coverage.xml reports/coverage.json reports/junit.xml \
		reports/pytest-report.html reports/pytest.log reports/quality_gate.log \
		reports/test_results.json reports/quality_gate.json .pytest_cache .coverage

docker-build:
	docker compose build
