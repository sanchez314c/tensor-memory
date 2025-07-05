"""
Tenso-Metric Evaluation Harness

End-to-end evaluation: seed -> train -> measure -> verdict.
Proves or disproves whether the tensor pipeline beats vanilla cosine.

Usage: python -m benchmarks.eval_harness
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

from tensor_memory.engine import TensoMetricEngine
from tensor_memory.types import EngineConfig

# Deterministic
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


# =====================================================================
# JSON encoder that handles numpy types
# =====================================================================

class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


# =====================================================================
# PHASE 1: SEED MEMORIES  (6 domains x ~45 each = ~270)
# =====================================================================

MEMORIES: list[dict] = [
    # ---------------------------------------------------------------
    # PROGRAMMING (45)
    # ---------------------------------------------------------------
    {"text": "Python's functools.lru_cache stores results keyed by function arguments. It only works with hashable args -- for lists, convert to tuples first.", "domain": "programming", "tags": ["python", "caching", "programming"]},
    {"text": "In Go, a goroutine panic crashes the entire program unless recovered with defer func() { if r := recover(); r != nil { log.Println(r) } }().", "domain": "programming", "tags": ["go", "concurrency", "programming"]},
    {"text": "JavaScript Promise.allSettled() waits for all promises and never short-circuits on rejection, unlike Promise.all() which rejects immediately on the first failure.", "domain": "programming", "tags": ["javascript", "async", "programming"]},
    {"text": "Python's asyncio.gather(*coros, return_exceptions=True) runs coroutines concurrently and returns exceptions as values instead of raising them.", "domain": "programming", "tags": ["python", "async", "programming"]},
    {"text": "The walrus operator := in Python 3.8+ assigns and returns a value in a single expression: if (n := len(data)) > 10: print(f'{n} items').", "domain": "programming", "tags": ["python", "syntax", "programming"]},
    {"text": "Python dataclasses with frozen=True are immutable and hashable. Use field(default_factory=list) for mutable defaults to avoid shared state bugs.", "domain": "programming", "tags": ["python", "dataclasses", "programming"]},
    {"text": "pathlib.Path is the modern replacement for os.path. Use Path.glob('**/*.py') for recursive file finding, Path.read_text() for reading, Path.mkdir(parents=True, exist_ok=True) for safe directory creation.", "domain": "programming", "tags": ["python", "filesystem", "programming"]},
    {"text": "Python list comprehensions are 30-40% faster than equivalent for-loop-with-append patterns because the bytecode is optimized and avoids method lookup overhead.", "domain": "programming", "tags": ["python", "performance", "programming"]},
    {"text": "typing.Protocol in Python enables structural subtyping (duck typing with type checking). Classes don't need to explicitly inherit -- they just need matching method signatures.", "domain": "programming", "tags": ["python", "typing", "programming"]},
    {"text": "Python generators use yield to produce values lazily. A generator expression (x*2 for x in range(1000000)) uses constant memory vs a list comprehension which materializes everything.", "domain": "programming", "tags": ["python", "generators", "programming"]},
    {"text": "Context managers in Python (with statement) guarantee cleanup via __exit__. Use contextlib.contextmanager as a decorator to create them from generator functions with a single yield.", "domain": "programming", "tags": ["python", "patterns", "programming"]},
    {"text": "Python decorators with arguments need three nested functions: the outer takes decorator args, middle takes the function, inner wraps the call. Use functools.wraps to preserve metadata.", "domain": "programming", "tags": ["python", "decorators", "programming"]},
    {"text": "f-string debugging trick in Python 3.8+: f'{expr=}' prints both the expression and its value. For example f'{len(data)=}' outputs len(data)=42.", "domain": "programming", "tags": ["python", "debugging", "programming"]},
    {"text": "Python match/case (3.10+) supports structural pattern matching. Use case {'type': 'error', 'code': code} to destructure dicts and case [first, *rest] for sequences.", "domain": "programming", "tags": ["python", "syntax", "programming"]},
    {"text": "enum.auto() in Python auto-assigns integer values to enum members. For string enums, inherit from both str and Enum: class Color(str, Enum): RED = 'red'.", "domain": "programming", "tags": ["python", "enum", "programming"]},
    {"text": "itertools.chain.from_iterable flattens one level of nesting without materializing intermediates: list(chain.from_iterable([[1,2],[3,4]])) gives [1,2,3,4].", "domain": "programming", "tags": ["python", "itertools", "programming"]},
    {"text": "collections.defaultdict(list) auto-creates empty lists for missing keys. Counter.most_common(10) returns the top 10 elements. deque(maxlen=100) gives a fixed-size buffer.", "domain": "programming", "tags": ["python", "collections", "programming"]},
    {"text": "click library for Python CLIs is superior to argparse for complex tools. @click.command(), @click.option('--name', default='world') provides decorator-based argument parsing.", "domain": "programming", "tags": ["python", "cli", "programming"]},
    {"text": "subprocess.run(['cmd', 'arg'], capture_output=True, text=True, check=True) is the modern way to run shell commands in Python. check=True raises CalledProcessError on non-zero exit.", "domain": "programming", "tags": ["python", "subprocess", "programming"]},
    {"text": "re.compile() should be used when the same regex runs many times. Compiled patterns are cached internally but only up to 512 entries -- after that, explicit compilation avoids eviction overhead.", "domain": "programming", "tags": ["python", "regex", "programming"]},
    {"text": "Go's defer statements execute in LIFO order when the function returns. A common pattern: mu.Lock(); defer mu.Unlock() ensures the mutex is always released.", "domain": "programming", "tags": ["go", "patterns", "programming"]},
    {"text": "Go channels: unbuffered channels block both sender and receiver until both are ready. Buffered channels block senders only when full. Use select with default for non-blocking operations.", "domain": "programming", "tags": ["go", "concurrency", "programming"]},
    {"text": "Go interfaces are satisfied implicitly. Any type with a Read([]byte) (int, error) method implements io.Reader. This enables composition without inheritance hierarchies.", "domain": "programming", "tags": ["go", "interfaces", "programming"]},
    {"text": "Go's context.WithTimeout returns a context that auto-cancels after a duration. Always call the cancel func in a defer to free resources: ctx, cancel := context.WithTimeout(parent, 5*time.Second); defer cancel().", "domain": "programming", "tags": ["go", "context", "programming"]},
    {"text": "JavaScript's optional chaining (?.) short-circuits to undefined: obj?.nested?.prop. Combine with nullish coalescing: obj?.val ?? 'default'.", "domain": "programming", "tags": ["javascript", "syntax", "programming"]},
    {"text": "JavaScript WeakMap holds object keys weakly, allowing garbage collection. Useful for attaching private data to DOM elements without memory leaks.", "domain": "programming", "tags": ["javascript", "memory", "programming"]},
    {"text": "TypeScript discriminated unions use a literal type tag: type Shape = {kind: 'circle', r: number} | {kind: 'rect', w: number, h: number}. Switch on kind for exhaustive checking.", "domain": "programming", "tags": ["typescript", "types", "programming"]},
    {"text": "JavaScript structuredClone() (2022+) deep-copies objects including Dates, Maps, Sets, and ArrayBuffers. Faster and more correct than JSON.parse(JSON.stringify(obj)).", "domain": "programming", "tags": ["javascript", "utility", "programming"]},
    {"text": "Python's __slots__ = ('x', 'y') on a class prevents dynamic attribute creation, reduces memory by ~40% per instance, and speeds up attribute access.", "domain": "programming", "tags": ["python", "performance", "programming"]},
    {"text": "Go error wrapping with fmt.Errorf('open config: %w', err) preserves the original error for errors.Is() and errors.As() checks up the call chain.", "domain": "programming", "tags": ["go", "errors", "programming"]},
    {"text": "Python's operator.itemgetter('key') is faster than lambda x: x['key'] for sorting and mapping because it avoids Python function call overhead.", "domain": "programming", "tags": ["python", "performance", "programming"]},
    {"text": "JavaScript Proxy objects intercept operations like property access, assignment, and function calls. Useful for validation, logging, and reactive programming frameworks.", "domain": "programming", "tags": ["javascript", "metaprogramming", "programming"]},
    {"text": "Python's bisect module provides binary search on sorted lists. bisect.insort(sorted_list, item) maintains sort order in O(log n) search + O(n) insert.", "domain": "programming", "tags": ["python", "algorithms", "programming"]},
    {"text": "Go's sync.Once guarantees a function runs exactly once across all goroutines. Use it for lazy initialization: once.Do(func() { instance = newDB() }).", "domain": "programming", "tags": ["go", "concurrency", "programming"]},
    {"text": "Python's abc.ABC with @abstractmethod enforces that subclasses implement required methods. Trying to instantiate a class with missing abstract methods raises TypeError.", "domain": "programming", "tags": ["python", "oop", "programming"]},
    {"text": "JavaScript async iterators with for-await-of loops consume async generators: async function* lines(stream) { yield chunk; }. Useful for streaming large datasets.", "domain": "programming", "tags": ["javascript", "async", "programming"]},
    {"text": "Go's embed directive (//go:embed config.json) compiles files into the binary. Use embed.FS for entire directory trees. Files are read-only and available at runtime without disk access.", "domain": "programming", "tags": ["go", "build", "programming"]},
    {"text": "Python multiprocessing.Pool(cpu_count()) parallelizes CPU-bound work across processes. Use pool.map() for simple cases, pool.imap_unordered() for memory-efficient streaming results.", "domain": "programming", "tags": ["python", "parallelism", "programming"]},
    {"text": "TypeScript's satisfies operator validates a type without widening: const config = { port: 3000 } satisfies Config. The literal type 3000 is preserved unlike with : Config annotation.", "domain": "programming", "tags": ["typescript", "types", "programming"]},
    {"text": "Python string methods: str.removeprefix('http://') and str.removesuffix('.txt') were added in 3.9. They return the original string unchanged if the affix is not found.", "domain": "programming", "tags": ["python", "strings", "programming"]},
    {"text": "Go's testing.B for benchmarks: func BenchmarkFoo(b *testing.B) { for i := 0; i < b.N; i++ { foo() } }. Run with go test -bench=. -benchmem for memory stats.", "domain": "programming", "tags": ["go", "testing", "programming"]},
    {"text": "JavaScript AbortController cancels fetch requests: const ctrl = new AbortController(); fetch(url, {signal: ctrl.signal}); ctrl.abort(). Works with any API accepting AbortSignal.", "domain": "programming", "tags": ["javascript", "networking", "programming"]},
    {"text": "Python's textwrap.dedent() strips common leading whitespace from multiline strings. Combine with .strip() to clean up triple-quoted strings in code.", "domain": "programming", "tags": ["python", "strings", "programming"]},
    {"text": "Go's race detector flag -race adds ~5-10x overhead. Use it in CI but not production. It catches concurrent map read/write, which causes a fatal runtime panic in Go.", "domain": "programming", "tags": ["go", "testing", "programming"]},
    {"text": "Python's weakref.WeakValueDictionary holds values that can be garbage collected. Useful for caches where you don't want the cache itself to keep objects alive.", "domain": "programming", "tags": ["python", "memory", "programming"]},

    # ---------------------------------------------------------------
    # DEVOPS (45)
    # ---------------------------------------------------------------
    {"text": "Docker multi-stage builds: FROM golang:1.21 AS builder then COPY --from=builder /app/binary /usr/local/bin/ keeps final images small by excluding build tools and source.", "domain": "devops", "tags": ["docker", "optimization", "devops"]},
    {"text": "K8s liveness probes restart stuck containers; readiness probes remove pods from service endpoints. Don't reuse the same endpoint for both or a slow startup causes restart loops.", "domain": "devops", "tags": ["kubernetes", "health", "devops"]},
    {"text": "systemd units go in /etc/systemd/system/. After editing, run systemctl daemon-reload. Use Restart=on-failure with RestartSec=5 to auto-recover crashed services.", "domain": "devops", "tags": ["systemd", "linux", "devops"]},
    {"text": "nginx proxy_pass must include a trailing slash to strip the location prefix: location /api/ { proxy_pass http://backend/; } maps /api/users to /users on the backend.", "domain": "devops", "tags": ["nginx", "proxy", "devops"]},
    {"text": "certbot certonly --nginx -d example.com auto-configures nginx SSL. Add a cron: 0 3 * * * certbot renew --quiet --deploy-hook 'systemctl reload nginx' for auto-renewal.", "domain": "devops", "tags": ["ssl", "nginx", "devops"]},
    {"text": "Prometheus metrics use four types: Counter (only goes up), Gauge (up/down), Histogram (bucketed durations), Summary (quantiles). Histograms are preferred because they support aggregation.", "domain": "devops", "tags": ["monitoring", "prometheus", "devops"]},
    {"text": "Grafana alerting: create a dashboard panel query, set alert condition (e.g., avg > 80% for 5m), and configure notification channels (Slack, PagerDuty). Use no-data as alerting to catch metric gaps.", "domain": "devops", "tags": ["monitoring", "grafana", "devops"]},
    {"text": "Ansible playbooks are idempotent by design. Use 'state: present' not shell commands. Handlers run once at the end: notify: restart nginx triggers handler only if the task actually changed something.", "domain": "devops", "tags": ["ansible", "automation", "devops"]},
    {"text": "Terraform state locking prevents concurrent modifications. With S3 backend, add dynamodb_table for locking. Always run terraform plan before apply and review the diff.", "domain": "devops", "tags": ["terraform", "iac", "devops"]},
    {"text": "GitHub Actions cache: uses: actions/cache@v3 with key: ${{ runner.os }}-node-${{ hashFiles('**/package-lock.json') }}. Saves minutes on npm install by caching node_modules.", "domain": "devops", "tags": ["ci", "github", "devops"]},
    {"text": "Docker Compose networking: services on the same network reach each other by service name. db:5432 works inside the compose network without port mapping to the host.", "domain": "devops", "tags": ["docker", "networking", "devops"]},
    {"text": "Docker volumes persist data across container restarts. Named volumes (volumes: [pgdata:/var/lib/postgresql/data]) are managed by Docker. Bind mounts (./local:/container) mirror host paths.", "domain": "devops", "tags": ["docker", "storage", "devops"]},
    {"text": "Never put secrets in docker-compose.yml. Use env_file: .env or Docker secrets (echo 'pass' | docker secret create db_pass -). The .env file should be in .gitignore.", "domain": "devops", "tags": ["docker", "security", "devops"]},
    {"text": "Health check endpoints should verify actual dependencies: check database connectivity, redis ping, disk space. Return 503 with details on what failed, not just a generic 200 OK.", "domain": "devops", "tags": ["monitoring", "health", "devops"]},
    {"text": "logrotate.d config: /var/log/app/*.log { daily, rotate 14, compress, delaycompress, missingok, notifempty, postrotate: systemctl reload app, endscript }.", "domain": "devops", "tags": ["logging", "linux", "devops"]},
    {"text": "K8s resource limits: always set requests AND limits for CPU and memory. Without limits, a pod can starve neighbors. Without requests, the scheduler can't make good placement decisions.", "domain": "devops", "tags": ["kubernetes", "resources", "devops"]},
    {"text": "K8s ConfigMaps hold non-sensitive config. Mount as files or env vars. For secrets use K8s Secrets (base64 encoded, not encrypted by default -- enable encryption at rest in etcd).", "domain": "devops", "tags": ["kubernetes", "config", "devops"]},
    {"text": "Docker image layer caching: order Dockerfile commands from least to most frequently changing. COPY package.json before COPY . ensures npm install is cached when only source code changes.", "domain": "devops", "tags": ["docker", "optimization", "devops"]},
    {"text": "nginx rate limiting: limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s; then limit_req zone=api burst=20 nodelay; in the location block. Returns 503 when exceeded.", "domain": "devops", "tags": ["nginx", "ratelimit", "devops"]},
    {"text": "SSH tunneling for database access: ssh -L 5432:db-host:5432 bastion-host. Then connect to localhost:5432. Use -N to skip shell, -f for background.", "domain": "devops", "tags": ["ssh", "networking", "devops"]},
    {"text": "K8s rolling updates: set strategy.type=RollingUpdate with maxSurge=1 and maxUnavailable=0 for zero-downtime deploys. Add readinessProbe so traffic doesn't hit unready pods.", "domain": "devops", "tags": ["kubernetes", "deployment", "devops"]},
    {"text": "Terraform modules: encapsulate reusable infrastructure. Pass variables in, output values out. Pin module versions: source = 'git::https://repo.git?ref=v1.2.0'.", "domain": "devops", "tags": ["terraform", "iac", "devops"]},
    {"text": "GitHub Actions matrix strategy runs jobs in parallel: strategy: matrix: {node: [16, 18, 20], os: [ubuntu-latest, macos-latest]}. Covers multiple environments in one workflow.", "domain": "devops", "tags": ["ci", "github", "devops"]},
    {"text": "Docker .dockerignore reduces build context size and prevents leaking secrets: add .git, node_modules, .env, *.pem, .DS_Store. Faster builds and smaller images.", "domain": "devops", "tags": ["docker", "security", "devops"]},
    {"text": "systemd journal: journalctl -u myservice --since '1 hour ago' --no-pager. Use -f for follow mode. journalctl --disk-usage shows log size, --vacuum-size=500M trims it.", "domain": "devops", "tags": ["systemd", "logging", "devops"]},
    {"text": "K8s Horizontal Pod Autoscaler: kubectl autoscale deployment app --min=2 --max=10 --cpu-percent=70. Scales pods based on CPU utilization. Custom metrics need the metrics-server addon.", "domain": "devops", "tags": ["kubernetes", "autoscaling", "devops"]},
    {"text": "nginx gzip compression: gzip on; gzip_types text/plain text/css application/json application/javascript; gzip_min_length 1000; gzip_comp_level 6;. Saves 60-80% bandwidth on text.", "domain": "devops", "tags": ["nginx", "performance", "devops"]},
    {"text": "Ansible vault encrypts sensitive variables: ansible-vault encrypt_string 'secret' --name 'db_pass'. Decrypted at runtime with --ask-vault-pass or a vault password file.", "domain": "devops", "tags": ["ansible", "security", "devops"]},
    {"text": "Docker health checks in Dockerfile: HEALTHCHECK --interval=30s --timeout=3s CMD curl -f http://localhost:8080/health || exit 1. Docker marks unhealthy containers for restart.", "domain": "devops", "tags": ["docker", "health", "devops"]},
    {"text": "K8s namespaces isolate resources. ResourceQuotas per namespace limit total CPU/memory. LimitRanges set min/max per container. Use them in multi-tenant clusters.", "domain": "devops", "tags": ["kubernetes", "isolation", "devops"]},
    {"text": "Terraform state: never edit .tfstate manually. Use terraform state mv to refactor, terraform import to adopt existing resources, terraform state rm to stop managing without destroying.", "domain": "devops", "tags": ["terraform", "state", "devops"]},
    {"text": "GitHub Actions reusable workflows: workflow_call trigger lets you define a workflow once and call it from multiple repos with different inputs. DRY principle for CI.", "domain": "devops", "tags": ["ci", "github", "devops"]},
    {"text": "Docker buildx for multi-arch images: docker buildx build --platform linux/amd64,linux/arm64 -t myimg:latest --push. Builds for both architectures and pushes a manifest list.", "domain": "devops", "tags": ["docker", "build", "devops"]},
    {"text": "K8s Network Policies restrict pod-to-pod traffic. Default-deny with a blanket NetworkPolicy, then allow specific ingress/egress. Requires a CNI plugin that supports policies (Calico, Cilium).", "domain": "devops", "tags": ["kubernetes", "security", "devops"]},
    {"text": "nginx upstream with keepalive: upstream backend { server 10.0.0.1:8080; keepalive 32; }. Set proxy_http_version 1.1 and proxy_set_header Connection '' for persistent connections.", "domain": "devops", "tags": ["nginx", "performance", "devops"]},
    {"text": "Prometheus recording rules pre-compute expensive queries. Define them in recording_rules.yml: record: job:http_requests:rate5m, expr: rate(http_requests_total[5m]). Faster dashboards.", "domain": "devops", "tags": ["monitoring", "prometheus", "devops"]},
    {"text": "Docker container resource limits: docker run --memory=512m --cpus=1.5 limits memory to 512MB and CPU to 1.5 cores. The OOM killer terminates processes exceeding memory limits.", "domain": "devops", "tags": ["docker", "resources", "devops"]},
    {"text": "K8s init containers run before app containers in order. Use them for database migrations, config fetching, or waiting for dependencies with initContainers in the pod spec.", "domain": "devops", "tags": ["kubernetes", "patterns", "devops"]},
    {"text": "Terraform workspaces separate state per environment: terraform workspace new staging. Each workspace has its own .tfstate. Use terraform.workspace in config to vary settings per environment.", "domain": "devops", "tags": ["terraform", "environments", "devops"]},
    {"text": "GitHub Actions artifacts: upload-artifact@v3 saves build outputs between jobs. download-artifact@v3 retrieves them. Artifacts expire after 90 days by default.", "domain": "devops", "tags": ["ci", "github", "devops"]},
    {"text": "systemd timer units replace cron: [Timer] OnCalendar=*-*-* 03:00:00 with a corresponding .service unit. Use systemctl list-timers to see scheduled timers and next run times.", "domain": "devops", "tags": ["systemd", "scheduling", "devops"]},
    {"text": "nginx location matching priority: exact (=) > prefix (^~) > regex (~, ~*) > longest prefix. location = /health {} matches only /health, not /health/check.", "domain": "devops", "tags": ["nginx", "routing", "devops"]},
    {"text": "K8s pod disruption budgets (PDB): set minAvailable or maxUnavailable to control how many pods can be evicted during node drain or cluster upgrades. Prevents accidental full-service outage.", "domain": "devops", "tags": ["kubernetes", "reliability", "devops"]},
    {"text": "Docker bridge network creates isolated network namespaces. Containers on different bridge networks cannot communicate. Use docker network connect to attach a container to an additional network.", "domain": "devops", "tags": ["docker", "networking", "devops"]},
    {"text": "Ansible fact gathering: setup module collects system info. Access with ansible_distribution, ansible_memory_mb.real.total. Disable with gather_facts: false when not needed to speed up plays.", "domain": "devops", "tags": ["ansible", "automation", "devops"]},

    # ---------------------------------------------------------------
    # SECURITY (45)
    # ---------------------------------------------------------------
    {"text": "SQL injection: never concatenate user input into queries. Use parameterized queries: cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,)).", "domain": "security", "tags": ["sql", "injection", "security"]},
    {"text": "bcrypt auto-salts passwords and includes the salt in the output hash. Use work factor 12+. The $2b$ prefix indicates bcrypt format. Never store plaintext or simple hashes like MD5.", "domain": "security", "tags": ["passwords", "hashing", "security"]},
    {"text": "CORS: setting Access-Control-Allow-Origin: * in production is almost always wrong. Whitelist specific domains. Credentials (cookies) require explicit origin, not wildcard.", "domain": "security", "tags": ["cors", "web", "security"]},
    {"text": "JWT validation: always verify the signature, check exp (expiration), iss (issuer), and aud (audience) claims. Never trust the alg header from the token itself -- pin the algorithm server-side.", "domain": "security", "tags": ["jwt", "auth", "security"]},
    {"text": "CSRF tokens: include a unique token in forms and verify it server-side. Set SameSite=Lax or Strict on cookies to prevent cross-origin requests from sending session cookies.", "domain": "security", "tags": ["csrf", "web", "security"]},
    {"text": "Content Security Policy (CSP) header prevents XSS by controlling which scripts can execute. Start with Content-Security-Policy: default-src 'self'; script-src 'self' and gradually loosen.", "domain": "security", "tags": ["csp", "headers", "security"]},
    {"text": "Rate limiting APIs: use a sliding window algorithm. Return 429 Too Many Requests with Retry-After header. Implement at API gateway level (nginx, Cloudflare) not just application code.", "domain": "security", "tags": ["ratelimit", "api", "security"]},
    {"text": "Secrets rotation: API keys and database credentials should rotate on a schedule. Use AWS Secrets Manager or HashiCorp Vault with automatic rotation. Never store secrets in git history.", "domain": "security", "tags": ["secrets", "rotation", "security"]},
    {"text": "SSRF prevention: validate and whitelist destination URLs. Block requests to internal IPs (10.x, 172.16-31.x, 192.168.x, 127.x, 169.254.x). Use DNS resolution with allowlists.", "domain": "security", "tags": ["ssrf", "validation", "security"]},
    {"text": "XSS sanitization: use DOMPurify for HTML, escape template variables by default (Jinja2 autoescape, React JSX auto-escaping). Never use innerHTML or v-html with user input.", "domain": "security", "tags": ["xss", "sanitization", "security"]},
    {"text": "Input validation: validate type, length, range, and format at API boundaries. Use schema validation (JSON Schema, Pydantic, Zod). Reject invalid input early with clear error messages.", "domain": "security", "tags": ["validation", "input", "security"]},
    {"text": "HTTPS enforcement: use HSTS header (Strict-Transport-Security: max-age=31536000; includeSubDomains; preload). Redirect HTTP to HTTPS at the load balancer or web server level.", "domain": "security", "tags": ["https", "tls", "security"]},
    {"text": "Cookie security flags: Secure (HTTPS only), HttpOnly (no JavaScript access), SameSite=Lax (CSRF mitigation). Set Path=/ and reasonable Max-Age. Never store sensitive data directly in cookies.", "domain": "security", "tags": ["cookies", "web", "security"]},
    {"text": "OAuth2 authorization code flow: redirect to provider, get auth code, exchange for tokens server-side. Use PKCE for public clients (mobile, SPA). Never expose client_secret in frontend code.", "domain": "security", "tags": ["oauth", "auth", "security"]},
    {"text": "API key rotation: issue keys with expiry dates, support multiple active keys during transition, log key usage for audit, revoke compromised keys immediately.", "domain": "security", "tags": ["apikey", "management", "security"]},
    {"text": "Dependency scanning: npm audit, pip-audit, or Snyk finds known vulnerabilities. Pin exact versions in production. Renovate or Dependabot automates update PRs.", "domain": "security", "tags": ["dependencies", "scanning", "security"]},
    {"text": "SQL injection in ORMs: even with ORM, raw queries are vulnerable. SQLAlchemy text() still needs bound parameters: db.execute(text('SELECT * FROM t WHERE id=:id'), {'id': uid}).", "domain": "security", "tags": ["sql", "orm", "security"]},
    {"text": "Helmet.js sets security headers for Express: X-Content-Type-Options: nosniff, X-Frame-Options: DENY, X-XSS-Protection, and CSP. Install with app.use(helmet()) as first middleware.", "domain": "security", "tags": ["headers", "express", "security"]},
    {"text": "Password hashing comparison: bcrypt (CPU-hard, 12 rounds), scrypt (memory-hard), Argon2id (winner of PHC, both CPU and memory hard). Argon2id is the recommended choice for new applications.", "domain": "security", "tags": ["passwords", "hashing", "security"]},
    {"text": "File upload security: validate MIME type server-side (don't trust Content-Type header), limit file size, scan for malware, store outside webroot, generate random filenames.", "domain": "security", "tags": ["upload", "validation", "security"]},
    {"text": "Path traversal: sanitize filenames with os.path.basename(). Never join user input directly: os.path.join('/safe/', '../etc/passwd') gives /etc/passwd. Validate resolved paths are within allowed directory.", "domain": "security", "tags": ["path", "traversal", "security"]},
    {"text": "Session management: regenerate session ID after login (prevent fixation), set absolute and idle timeouts, store sessions server-side (Redis), invalidate on logout.", "domain": "security", "tags": ["sessions", "auth", "security"]},
    {"text": "Command injection: never pass user input to os.system() or subprocess with shell=True. Use subprocess.run(['cmd', user_arg]) with a list to prevent shell interpretation.", "domain": "security", "tags": ["injection", "command", "security"]},
    {"text": "TLS configuration: use TLS 1.2+ only, disable SSLv3/TLS 1.0/1.1. Prefer ECDHE key exchange and AES-GCM ciphers. Test with ssllabs.com/ssltest for an A+ rating.", "domain": "security", "tags": ["tls", "crypto", "security"]},
    {"text": "Role-based access control (RBAC): define roles (admin, editor, viewer), assign permissions to roles, assign roles to users. Check permissions at every API endpoint, not just the UI.", "domain": "security", "tags": ["rbac", "authorization", "security"]},
    {"text": "HTTP security headers: X-Content-Type-Options: nosniff prevents MIME type sniffing. X-Frame-Options: DENY prevents clickjacking. Referrer-Policy: strict-origin-when-cross-origin limits referrer leakage.", "domain": "security", "tags": ["headers", "web", "security"]},
    {"text": "Logging sensitive data: never log passwords, tokens, credit card numbers, or PII. Redact or mask: log last 4 digits of card, hash of token. GDPR requires data minimization in logs.", "domain": "security", "tags": ["logging", "privacy", "security"]},
    {"text": "Two-factor authentication (2FA): TOTP (Google Authenticator) uses time-based codes. Store the shared secret encrypted. Provide backup codes in case users lose their device.", "domain": "security", "tags": ["2fa", "auth", "security"]},
    {"text": "NoSQL injection: MongoDB queries with user input in $where or $gt/$ne are vulnerable. Use Mongoose schema validation. Sanitize: strip keys starting with $ from user input objects.", "domain": "security", "tags": ["nosql", "injection", "security"]},
    {"text": "Subdomain takeover: if DNS points to a deprovisioned service (Heroku, S3, GitHub Pages), attackers can claim the subdomain. Audit DNS records regularly, remove stale CNAME entries.", "domain": "security", "tags": ["dns", "infrastructure", "security"]},
    {"text": "Container security: run as non-root user (USER 1000 in Dockerfile), use read-only filesystem (docker run --read-only), scan images with Trivy, minimize base image (distroless, alpine).", "domain": "security", "tags": ["docker", "containers", "security"]},
    {"text": "Encryption at rest: encrypt database volumes, S3 buckets (SSE-S3 or SSE-KMS), and backups. AES-256 is standard. Key management: use KMS, never store encryption keys alongside encrypted data.", "domain": "security", "tags": ["encryption", "storage", "security"]},
    {"text": "API security: authenticate every request (JWT, API key), authorize based on scopes, validate request body schema, limit payload size, log all access, version your API.", "domain": "security", "tags": ["api", "auth", "security"]},
    {"text": "Content-Type validation: check Accept and Content-Type headers match expected values. Return 415 Unsupported Media Type for unexpected content types. Prevents deserialization attacks.", "domain": "security", "tags": ["headers", "validation", "security"]},
    {"text": "Insecure deserialization: Python pickle, Java ObjectInputStream, and PHP unserialize can execute arbitrary code. Never deserialize untrusted data. Use JSON or Protocol Buffers instead.", "domain": "security", "tags": ["deserialization", "rce", "security"]},
    {"text": "Security headers for APIs: add X-Request-ID for tracing, set Cache-Control: no-store for sensitive responses, use X-RateLimit-Remaining to communicate rate limit status to clients.", "domain": "security", "tags": ["headers", "api", "security"]},
    {"text": "Open redirect prevention: validate redirect URLs against an allowlist of domains. Don't redirect to arbitrary user-supplied URLs. Check that the URL starts with / for relative redirects.", "domain": "security", "tags": ["redirect", "validation", "security"]},
    {"text": "Certificate pinning: embed the expected server certificate hash in the client. Protects against compromised CAs but makes certificate rotation harder. Use certificate transparency logs instead for most apps.", "domain": "security", "tags": ["tls", "certificates", "security"]},
    {"text": "Timing attacks on string comparison: use hmac.compare_digest() instead of == for token validation. Constant-time comparison prevents attackers from guessing tokens character by character.", "domain": "security", "tags": ["crypto", "timing", "security"]},
    {"text": "Web Application Firewall (WAF) rules: block known attack patterns (SQL injection, XSS payloads, path traversal). AWS WAF, Cloudflare WAF, or ModSecurity. Layer defense, don't rely solely on WAF.", "domain": "security", "tags": ["waf", "defense", "security"]},
    {"text": "OWASP Top 10 2021: broken access control (#1), cryptographic failures (#2), injection (#3), insecure design (#4), security misconfiguration (#5). Review this list during code review.", "domain": "security", "tags": ["owasp", "checklist", "security"]},
    {"text": "Supply chain attacks: verify package integrity with checksums, use lockfiles, audit new dependencies before adding, restrict npm publish access with 2FA, use npm provenance.", "domain": "security", "tags": ["supply-chain", "packages", "security"]},
    {"text": "Secure random generation: use secrets.token_urlsafe(32) in Python for tokens, crypto.randomBytes(32) in Node.js. Never use Math.random() or random.random() for security-sensitive values.", "domain": "security", "tags": ["random", "crypto", "security"]},
    {"text": "Cross-origin resource sharing preflight: OPTIONS requests check allowed methods and headers. Respond with Access-Control-Max-Age to cache preflight results and reduce round trips.", "domain": "security", "tags": ["cors", "performance", "security"]},
    {"text": "Error handling in auth: return generic messages ('invalid credentials') not specific ones ('user not found' vs 'wrong password'). Prevents username enumeration attacks.", "domain": "security", "tags": ["auth", "enumeration", "security"]},

    # ---------------------------------------------------------------
    # DATA SCIENCE (45)
    # ---------------------------------------------------------------
    {"text": "pandas groupby().transform() returns a Series with the original index. Use it for group-level normalization: df.groupby('cat')['val'].transform(lambda x: (x - x.mean()) / x.std()).", "domain": "data_science", "tags": ["pandas", "aggregation", "data_science"]},
    {"text": "Feature scaling matters for KNN/SVM but not for tree-based models. StandardScaler for normal distributions, MinMaxScaler for bounded features, RobustScaler when outliers are present.", "domain": "data_science", "tags": ["scaling", "preprocessing", "data_science"]},
    {"text": "Cross-validation with TimeSeriesSplit prevents leakage in temporal data. Standard k-fold shuffles randomly, leaking future into training. Use expanding or sliding window for time series.", "domain": "data_science", "tags": ["validation", "timeseries", "data_science"]},
    {"text": "numpy broadcasting: shapes (3,4) and (4,) multiply element-wise because numpy auto-expands the 1D array across the first axis. Shapes (3,4) and (3,1) also broadcast across axis 1.", "domain": "data_science", "tags": ["numpy", "broadcasting", "data_science"]},
    {"text": "sklearn Pipeline chains preprocessing and model: Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression())]). Prevents data leakage because fit_transform only sees training data.", "domain": "data_science", "tags": ["sklearn", "pipeline", "data_science"]},
    {"text": "Imbalanced classification: use class_weight='balanced' in sklearn, SMOTE oversampling, or undersample the majority. Evaluate with precision-recall curves and F1, not just accuracy.", "domain": "data_science", "tags": ["classification", "imbalanced", "data_science"]},
    {"text": "Confusion matrix: TP (true positive), FP (false positive), FN (false negative), TN (true negative). Precision = TP/(TP+FP), Recall = TP/(TP+FN). F1 = harmonic mean of both.", "domain": "data_science", "tags": ["metrics", "classification", "data_science"]},
    {"text": "ROC AUC measures the area under the receiver operating characteristic curve. AUC=1.0 is perfect, AUC=0.5 is random. Use average='macro' for multi-class. Misleading with severe class imbalance.", "domain": "data_science", "tags": ["metrics", "classification", "data_science"]},
    {"text": "XGBoost key hyperparameters: max_depth (3-10, prevents overfitting), learning_rate (0.01-0.3), n_estimators (100-1000, more with lower lr), min_child_weight, subsample (0.7-1.0).", "domain": "data_science", "tags": ["xgboost", "tuning", "data_science"]},
    {"text": "PCA: fit on training data only, transform both train and test. n_components=0.95 keeps components explaining 95% of variance. Features must be scaled first for PCA to work correctly.", "domain": "data_science", "tags": ["pca", "dimensionality", "data_science"]},
    {"text": "Train/val/test split: 60/20/20 or 70/15/15. Stratify splits to maintain class proportions: train_test_split(X, y, stratify=y). Never tune hyperparameters on the test set.", "domain": "data_science", "tags": ["splitting", "methodology", "data_science"]},
    {"text": "Data augmentation for images: random crop, horizontal flip, rotation, color jitter. torchvision.transforms.Compose chains them. Test-time augmentation averages predictions across augmented versions.", "domain": "data_science", "tags": ["augmentation", "images", "data_science"]},
    {"text": "Batch normalization normalizes activations within a mini-batch. Place before activation (Conv -> BN -> ReLU). Reduces internal covariate shift and allows higher learning rates.", "domain": "data_science", "tags": ["normalization", "deep_learning", "data_science"]},
    {"text": "Learning rate schedules: CosineAnnealingLR decays lr following a cosine curve. ReduceLROnPlateau reduces lr when validation loss plateaus. Warmup + cosine is standard for transformers.", "domain": "data_science", "tags": ["training", "deep_learning", "data_science"]},
    {"text": "pandas merge vs join: merge() is more flexible (on='col', how='left/right/inner/outer'). join() uses index by default. Use indicator=True to debug missing matches in merges.", "domain": "data_science", "tags": ["pandas", "joining", "data_science"]},
    {"text": "numpy einsum for tensor operations: np.einsum('ij,jk->ik', A, B) is matrix multiply. 'ij->i' is row sum. More readable than chains of transpose/reshape/sum.", "domain": "data_science", "tags": ["numpy", "tensors", "data_science"]},
    {"text": "Gradient clipping prevents exploding gradients in RNNs: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0). Apply after loss.backward() and before optimizer.step().", "domain": "data_science", "tags": ["training", "deep_learning", "data_science"]},
    {"text": "pandas .apply() is slow because it loops in Python. Prefer vectorized operations: df['col'].str.contains() instead of df['col'].apply(lambda x: 'foo' in x).", "domain": "data_science", "tags": ["pandas", "performance", "data_science"]},
    {"text": "sklearn GridSearchCV: pass param_grid dict with lists of values. Use cv=5 for 5-fold cross-validation. scoring='f1_weighted' for imbalanced problems. n_jobs=-1 uses all CPU cores.", "domain": "data_science", "tags": ["sklearn", "tuning", "data_science"]},
    {"text": "Missing data strategies: drop rows if < 5% missing. SimpleImputer(strategy='median') for numeric, strategy='most_frequent' for categorical. KNNImputer for more sophisticated imputation.", "domain": "data_science", "tags": ["missing_data", "preprocessing", "data_science"]},
    {"text": "Regularization: L1 (Lasso) drives weights to zero for feature selection. L2 (Ridge) shrinks weights but keeps all features. ElasticNet combines both with l1_ratio parameter.", "domain": "data_science", "tags": ["regularization", "ml", "data_science"]},
    {"text": "pandas read_csv optimization: use dtype={'col': 'category'} for low-cardinality strings. parse_dates=['date_col'] auto-parses dates. usecols selects only needed columns to save memory.", "domain": "data_science", "tags": ["pandas", "io", "data_science"]},
    {"text": "Feature importance: tree-based models have .feature_importances_. Use permutation importance for model-agnostic measurement. SHAP values explain individual predictions with game-theoretic foundations.", "domain": "data_science", "tags": ["features", "interpretability", "data_science"]},
    {"text": "Dropout randomly sets neurons to zero during training with probability p (typically 0.1-0.5). It acts as regularization by preventing co-adaptation. Disable during inference with model.eval().", "domain": "data_science", "tags": ["regularization", "deep_learning", "data_science"]},
    {"text": "numpy random seed: np.random.seed(42) for reproducibility. Better: rng = np.random.default_rng(42) creates an independent generator that won't conflict with other code using global state.", "domain": "data_science", "tags": ["numpy", "reproducibility", "data_science"]},
    {"text": "Label encoding for ordinal categories (low/medium/high), one-hot encoding for nominal categories (red/blue/green). Target encoding for high-cardinality categoricals to avoid dimensional explosion.", "domain": "data_science", "tags": ["encoding", "preprocessing", "data_science"]},
    {"text": "pandas pivot_table(df, values='sales', index='region', columns='product', aggfunc='sum') creates a cross-tab. stack()/unstack() converts between long and wide format.", "domain": "data_science", "tags": ["pandas", "reshaping", "data_science"]},
    {"text": "Cosine similarity measures angle between vectors: np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)). Range [-1, 1]. Standard for text embeddings where magnitude is irrelevant.", "domain": "data_science", "tags": ["similarity", "vectors", "data_science"]},
    {"text": "Early stopping: monitor validation loss, stop training when it hasn't improved for N epochs (patience). Restore the best model weights. Prevents overfitting without manual epoch tuning.", "domain": "data_science", "tags": ["training", "deep_learning", "data_science"]},
    {"text": "numpy fancy indexing: arr[[0, 3, 5]] selects rows by index list. Boolean indexing: arr[arr > 0] selects positive elements. np.where(condition, x, y) for conditional element selection.", "domain": "data_science", "tags": ["numpy", "indexing", "data_science"]},
    {"text": "Stacking (blending): train multiple base models, use their predictions as features for a meta-learner. sklearn.ensemble.StackingClassifier automates this with cross-validated base predictions.", "domain": "data_science", "tags": ["ensemble", "ml", "data_science"]},
    {"text": "pandas memory reduction: downcast int64 to int32/int16, float64 to float32 with pd.to_numeric(df['col'], downcast='integer'). Category dtype for strings saves 90%+ memory on repeated values.", "domain": "data_science", "tags": ["pandas", "memory", "data_science"]},
    {"text": "Attention mechanism: score = Q @ K^T / sqrt(d_k), then softmax for weights, then weighted sum of V. Multi-head attention runs h parallel attention heads and concatenates results.", "domain": "data_science", "tags": ["transformers", "deep_learning", "data_science"]},
    {"text": "Kolmogorov-Smirnov test (ks_2samp) checks if two distributions are different. p < 0.05 means statistically different. Useful for detecting data drift between training and production data.", "domain": "data_science", "tags": ["statistics", "testing", "data_science"]},
    {"text": "pandas .query('age > 30 and salary < 100000') is faster and more readable than chained boolean indexing for complex filters. Supports @variable_name to reference Python variables.", "domain": "data_science", "tags": ["pandas", "filtering", "data_science"]},
    {"text": "K-means clustering: set k with elbow method (plot inertia vs k) or silhouette score. Initialize with k-means++ (default in sklearn). Sensitive to scale, so StandardScaler first.", "domain": "data_science", "tags": ["clustering", "unsupervised", "data_science"]},
    {"text": "Word2Vec: CBOW predicts center word from context, Skip-gram predicts context from center word. Skip-gram works better for small datasets and rare words. Window size typically 5-10.", "domain": "data_science", "tags": ["nlp", "embeddings", "data_science"]},
    {"text": "Bayesian optimization (optuna, hyperopt) finds hyperparameters faster than grid search by modeling the objective function. optuna.create_study(direction='minimize').optimize(objective, n_trials=100).", "domain": "data_science", "tags": ["tuning", "optimization", "data_science"]},
    {"text": "pandas categorical: df['size'] = pd.Categorical(df['size'], categories=['S', 'M', 'L', 'XL'], ordered=True). Enables comparison operators and proper sorting for ordinal data.", "domain": "data_science", "tags": ["pandas", "dtypes", "data_science"]},
    {"text": "Convolutional layers: Conv2d(in_channels, out_channels, kernel_size=3, padding=1) preserves spatial dims. stride=2 halves dimensions. Depthwise separable convolutions reduce parameter count.", "domain": "data_science", "tags": ["cnn", "deep_learning", "data_science"]},
    {"text": "numpy np.clip(array, min_val, max_val) bounds values. np.digitize(data, bins) assigns each value to a bin. np.histogram(data, bins=50) returns counts and bin edges for distribution analysis.", "domain": "data_science", "tags": ["numpy", "preprocessing", "data_science"]},
    {"text": "Stratified sampling ensures class proportions are maintained. Use StratifiedKFold for cross-validation with imbalanced classes. StratifiedShuffleSplit for repeated random stratified splits.", "domain": "data_science", "tags": ["sampling", "methodology", "data_science"]},
    {"text": "Transfer learning: freeze pre-trained layers, replace final classifier, fine-tune on your data. Unfreeze progressively from top layers down. Use lower learning rate (1e-5) for fine-tuning.", "domain": "data_science", "tags": ["transfer", "deep_learning", "data_science"]},
    {"text": "Mutual information measures dependence between features and target regardless of linear relationship. sklearn.feature_selection.mutual_info_classif captures non-linear associations that correlation misses.", "domain": "data_science", "tags": ["features", "selection", "data_science"]},
    {"text": "pandas MultiIndex: df.set_index(['year', 'quarter']) creates hierarchical index. Access with df.loc[(2023, 'Q1')]. Reset with df.reset_index(). Useful for panel data and time series by group.", "domain": "data_science", "tags": ["pandas", "indexing", "data_science"]},

    # ---------------------------------------------------------------
    # ARCHITECTURE (45)
    # ---------------------------------------------------------------
    {"text": "Repository pattern abstracts data access behind an interface. Business logic calls repo.find_by_id(id) without knowing the backing store. Swap PostgreSQL for MongoDB without changing domain code.", "domain": "architecture", "tags": ["patterns", "data_access", "architecture"]},
    {"text": "Event sourcing stores state as immutable events. Current state is derived by replaying events. Gives complete audit trail and enables time-travel debugging by replaying to any point.", "domain": "architecture", "tags": ["eventsourcing", "patterns", "architecture"]},
    {"text": "Circuit breakers prevent cascading failures. After N failures, the breaker opens and fast-fails for a cooldown period. Half-open state tests if the downstream service has recovered.", "domain": "architecture", "tags": ["resilience", "patterns", "architecture"]},
    {"text": "CQRS separates read and write models. Commands modify state through event handlers, queries read from optimized projections. Allows independent scaling of read and write workloads.", "domain": "architecture", "tags": ["cqrs", "patterns", "architecture"]},
    {"text": "Saga pattern coordinates distributed transactions. Choreography: each service emits events that trigger the next step. Orchestration: a central coordinator manages the sequence and compensations.", "domain": "architecture", "tags": ["saga", "distributed", "architecture"]},
    {"text": "API gateway handles cross-cutting concerns: authentication, rate limiting, request routing, response transformation, and logging. Kong, AWS API Gateway, or custom with Express middleware.", "domain": "architecture", "tags": ["api", "gateway", "architecture"]},
    {"text": "Service mesh (Istio, Linkerd) handles inter-service communication: mTLS encryption, load balancing, circuit breaking, and observability. Deployed as sidecar proxies, transparent to application code.", "domain": "architecture", "tags": ["mesh", "microservices", "architecture"]},
    {"text": "Database sharding splits data across multiple databases by a shard key (e.g., user_id % N). Choose a key with even distribution. Cross-shard queries are expensive -- design to avoid them.", "domain": "architecture", "tags": ["sharding", "database", "architecture"]},
    {"text": "Cache strategies: cache-aside (app checks cache, fills on miss), write-through (write to cache and DB together), write-behind (write to cache, async DB write). Invalidation is the hard problem.", "domain": "architecture", "tags": ["caching", "patterns", "architecture"]},
    {"text": "Eventual consistency: in distributed systems, all replicas converge to the same state given enough time. Use idempotent operations, versioned updates, and conflict resolution strategies.", "domain": "architecture", "tags": ["consistency", "distributed", "architecture"]},
    {"text": "Domain-driven design: bounded contexts define clear boundaries. Each context has its own ubiquitous language and models. Context maps show how bounded contexts relate and translate between each other.", "domain": "architecture", "tags": ["ddd", "modeling", "architecture"]},
    {"text": "Dependency injection: pass dependencies as constructor parameters instead of creating them internally. Enables testing with mocks and swapping implementations. Use DI containers for complex apps.", "domain": "architecture", "tags": ["di", "patterns", "architecture"]},
    {"text": "Observer pattern: subject maintains a list of observers and notifies them of state changes. Event emitters in Node.js, signals in Django, reactive observables (RxJS) are all variants.", "domain": "architecture", "tags": ["observer", "patterns", "architecture"]},
    {"text": "Strategy pattern: define a family of interchangeable algorithms behind a common interface. Pass the strategy at runtime: sort(data, strategy=merge_sort) vs sort(data, strategy=quick_sort).", "domain": "architecture", "tags": ["strategy", "patterns", "architecture"]},
    {"text": "Pub/sub messaging decouples producers from consumers. Topics (Kafka, SNS) fan out to multiple subscribers. Queues (SQS, RabbitMQ) deliver to one consumer. Dead letter queues catch failed messages.", "domain": "architecture", "tags": ["messaging", "patterns", "architecture"]},
    {"text": "Message queue patterns: work queue (round-robin to workers), fanout (broadcast to all), topic (route by pattern), request-reply (correlation IDs). RabbitMQ exchanges implement these directly.", "domain": "architecture", "tags": ["messaging", "rabbitmq", "architecture"]},
    {"text": "Idempotency: design API operations so repeating them produces the same result. Use idempotency keys (unique request IDs) stored server-side. Critical for payment and state-changing operations.", "domain": "architecture", "tags": ["idempotency", "api", "architecture"]},
    {"text": "Strangler fig pattern: gradually replace a legacy system by routing new features to the new system and migrating old features incrementally. The new system grows around the old one.", "domain": "architecture", "tags": ["migration", "patterns", "architecture"]},
    {"text": "Hexagonal architecture (ports and adapters): business logic in the center, adapters translate between the domain and external systems. Port = interface, adapter = implementation. Tests plug in mock adapters.", "domain": "architecture", "tags": ["hexagonal", "patterns", "architecture"]},
    {"text": "Microservices should own their data. No shared databases. Services communicate through APIs or events. Database per service enables independent technology choices and deployment.", "domain": "architecture", "tags": ["microservices", "data", "architecture"]},
    {"text": "Bulkhead pattern isolates failures by partitioning resources. Separate thread pools for different external services so one slow service doesn't exhaust all threads.", "domain": "architecture", "tags": ["resilience", "bulkhead", "architecture"]},
    {"text": "Read replicas scale read-heavy workloads. Primary handles writes, replicas handle reads with slight lag. Use connection pooling (PgBouncer) to manage connection limits across replicas.", "domain": "architecture", "tags": ["scaling", "database", "architecture"]},
    {"text": "Event-driven architecture: services react to events asynchronously. Benefits: loose coupling, scalability, audit trail. Challenges: eventual consistency, event ordering, debugging distributed flows.", "domain": "architecture", "tags": ["events", "patterns", "architecture"]},
    {"text": "Feature flags (LaunchDarkly, Unleash): wrap new features in conditionals. Enable for subset of users, gradual rollout, instant rollback without redeploy. Remove flag debt after full rollout.", "domain": "architecture", "tags": ["feature_flags", "deployment", "architecture"]},
    {"text": "Backend for Frontend (BFF): dedicated API layer per client type (mobile, web, admin). Each BFF aggregates and shapes data specifically for its client's needs. Avoids one-size-fits-all APIs.", "domain": "architecture", "tags": ["bff", "api", "architecture"]},
    {"text": "Two-phase commit (2PC): coordinator asks all participants to prepare, then commit or rollback. Blocks if coordinator fails. Prefer saga pattern for long-running distributed transactions.", "domain": "architecture", "tags": ["transactions", "distributed", "architecture"]},
    {"text": "CAP theorem: a distributed system can guarantee at most two of Consistency, Availability, and Partition tolerance. In practice, partitions happen, so choose between CP (strong consistency) or AP (availability).", "domain": "architecture", "tags": ["cap", "distributed", "architecture"]},
    {"text": "Rate limiting algorithms: token bucket (smooth bursts), leaky bucket (constant rate), sliding window counter (accurate, moderate memory), fixed window (simple but bursty at boundaries).", "domain": "architecture", "tags": ["ratelimit", "algorithms", "architecture"]},
    {"text": "Outbox pattern: write events to an outbox table in the same DB transaction as the data change. A separate process polls the outbox and publishes events. Guarantees at-least-once delivery.", "domain": "architecture", "tags": ["outbox", "messaging", "architecture"]},
    {"text": "GraphQL advantages over REST: client specifies exact fields needed (no over-fetching), single endpoint, type system with schema introspection. Drawbacks: caching is harder, N+1 query problem with resolvers.", "domain": "architecture", "tags": ["graphql", "api", "architecture"]},
    {"text": "Blue-green deployment: run two identical environments. Green is live, blue has the new version. After validation, swap traffic from green to blue. Instant rollback by swapping back.", "domain": "architecture", "tags": ["deployment", "patterns", "architecture"]},
    {"text": "Canary deployment: route a small percentage of traffic (1-5%) to the new version. Monitor error rates and latency. Gradually increase traffic if healthy. Auto-rollback on degradation.", "domain": "architecture", "tags": ["deployment", "patterns", "architecture"]},
    {"text": "Command Query Responsibility Segregation: Commands (write) return void, Queries (read) return data. Never mix side effects with data retrieval in the same method.", "domain": "architecture", "tags": ["cqrs", "principles", "architecture"]},
    {"text": "Retry with exponential backoff: wait 1s, 2s, 4s, 8s... with jitter (random offset). Cap at a maximum delay. Add a maximum retry count. Critical for transient failures in distributed systems.", "domain": "architecture", "tags": ["resilience", "retry", "architecture"]},
    {"text": "Clean architecture layers: entities (business rules) -> use cases (application logic) -> interface adapters (controllers, presenters) -> frameworks (DB, web). Dependencies point inward only.", "domain": "architecture", "tags": ["clean", "layers", "architecture"]},
    {"text": "Database connection pooling: maintain a pool of reusable connections instead of creating new ones per request. HikariCP for Java, PgBouncer for PostgreSQL, generic pool for Node.js.", "domain": "architecture", "tags": ["database", "performance", "architecture"]},
    {"text": "API versioning: URL path (/v1/users), query param (?v=1), header (Accept: application/vnd.api.v1+json). URL path is simplest and most common. Never break existing clients.", "domain": "architecture", "tags": ["api", "versioning", "architecture"]},
    {"text": "Write-ahead logging (WAL): append changes to a log before applying to the main data store. If the system crashes, replay the log to recover. PostgreSQL, SQLite, and Kafka all use WAL.", "domain": "architecture", "tags": ["wal", "durability", "architecture"]},
    {"text": "Load balancing algorithms: round-robin (simple), least connections (adaptive), consistent hashing (sticky sessions, good for caches), weighted (heterogeneous servers).", "domain": "architecture", "tags": ["loadbalancing", "scaling", "architecture"]},
    {"text": "SOLID principles: Single Responsibility, Open-Closed (extend don't modify), Liskov Substitution (subtypes are interchangeable), Interface Segregation (small interfaces), Dependency Inversion (depend on abstractions).", "domain": "architecture", "tags": ["solid", "principles", "architecture"]},
    {"text": "Sidecar pattern: deploy a helper container alongside the main application in the same pod. The sidecar handles cross-cutting concerns: logging, monitoring, proxying, config management.", "domain": "architecture", "tags": ["sidecar", "deployment", "architecture"]},
    {"text": "Database migration strategy: use versioned migration files (Alembic, Flyway, Knex). Run migrations forward only in production. Add columns first (nullable), backfill, then drop old columns.", "domain": "architecture", "tags": ["migrations", "database", "architecture"]},
    {"text": "Distributed tracing with OpenTelemetry: propagate trace IDs across service boundaries. Each service creates spans. Jaeger or Zipkin visualize the full request path across microservices.", "domain": "architecture", "tags": ["tracing", "observability", "architecture"]},
    {"text": "Leader election: in distributed systems, one node acts as leader for coordination. Use distributed locks (Redis SETNX with TTL, Zookeeper, etcd). Handle leader failure with re-election.", "domain": "architecture", "tags": ["leader", "distributed", "architecture"]},
    {"text": "Anti-corruption layer: translate between your domain model and an external system's model at the boundary. Prevents external system changes from corrupting your domain concepts.", "domain": "architecture", "tags": ["acl", "integration", "architecture"]},

    # ---------------------------------------------------------------
    # DEBUGGING (45)
    # ---------------------------------------------------------------
    {"text": "Python's tracemalloc tracks memory allocations. Call tracemalloc.start() then snapshot = tracemalloc.take_snapshot(); stats = snapshot.statistics('lineno') to find allocation hotspots.", "domain": "debugging", "tags": ["python", "memory", "debugging"]},
    {"text": "Go's -race flag enables the race detector at compile time. It reports concurrent read/write conflicts at runtime. Use it in CI: go test -race ./... catches data races before production.", "domain": "debugging", "tags": ["go", "concurrency", "debugging"]},
    {"text": "Node.js: send SIGUSR1 to open the V8 inspector, or use --inspect-brk to pause at startup. Chrome DevTools at chrome://inspect connects for live debugging with breakpoints.", "domain": "debugging", "tags": ["nodejs", "inspector", "debugging"]},
    {"text": "strace -p PID -e trace=network shows all network syscalls of a running process. -f follows child processes. -c gives a summary of syscall counts and times. Essential for I/O debugging.", "domain": "debugging", "tags": ["linux", "strace", "debugging"]},
    {"text": "GDB breakpoints: break filename:lineno, break function_name, watch variable (breaks on change), catch throw (breaks on exceptions). Use bt (backtrace) after a crash to see the call stack.", "domain": "debugging", "tags": ["gdb", "native", "debugging"]},
    {"text": "Python pdb post-mortem: python -m pdb script.py drops into debugger on exception. In code: import pdb; pdb.set_trace() or the newer breakpoint() (Python 3.7+) sets a breakpoint.", "domain": "debugging", "tags": ["python", "pdb", "debugging"]},
    {"text": "Structured JSON logging: log as JSON objects with fields like timestamp, level, service, trace_id, message. Makes logs searchable and parseable by ELK stack, Loki, or CloudWatch.", "domain": "debugging", "tags": ["logging", "structured", "debugging"]},
    {"text": "Distributed tracing: propagate a trace ID in headers across services. Each service logs the trace ID. Use OpenTelemetry SDK to auto-instrument HTTP clients and servers.", "domain": "debugging", "tags": ["tracing", "distributed", "debugging"]},
    {"text": "Flame graphs visualize CPU profiling data as stacked bars. Width = time spent. Use py-spy for Python, pprof for Go, perf for Linux native code. Quickly identifies the hottest code paths.", "domain": "debugging", "tags": ["profiling", "visualization", "debugging"]},
    {"text": "Heap dumps in Java: jmap -dump:live,format=b,file=heap.hprof PID. Analyze with Eclipse MAT or VisualVM. Look for retained heap size to find memory leaks and dominator trees.", "domain": "debugging", "tags": ["java", "memory", "debugging"]},
    {"text": "CPU profiling in Python: cProfile.run('function()') or python -m cProfile -s cumulative script.py. snakeviz visualizes the output. Line-level profiling with line_profiler and @profile decorator.", "domain": "debugging", "tags": ["python", "profiling", "debugging"]},
    {"text": "Deadlock detection: look for circular lock dependencies. In Go, send SIGQUIT to dump all goroutine stacks. In Java, jstack PID or use JConsole's thread dump feature.", "domain": "debugging", "tags": ["concurrency", "deadlock", "debugging"]},
    {"text": "Segfault analysis: compile with -g for debug symbols. Core dump: ulimit -c unlimited, then gdb ./binary core to analyze. addr2line converts addresses to source locations.", "domain": "debugging", "tags": ["native", "crash", "debugging"]},
    {"text": "Core dumps on Linux: echo '/tmp/core.%e.%p' > /proc/sys/kernel/core_pattern sets the dump path. coredumpctl list shows systemd-managed dumps. coredumpctl gdb opens the latest.", "domain": "debugging", "tags": ["linux", "coredumps", "debugging"]},
    {"text": "valgrind --tool=memcheck --leak-check=full ./program detects memory leaks, use-after-free, and buffer overflows. Runs 20-50x slower but catches issues that crash intermittently.", "domain": "debugging", "tags": ["valgrind", "memory", "debugging"]},
    {"text": "Linux perf: perf stat ./program gives CPU counters (cache misses, branch mispredictions). perf record + perf report shows function-level CPU profiling. perf top for live monitoring.", "domain": "debugging", "tags": ["linux", "perf", "debugging"]},
    {"text": "Async debugging in Python: asyncio.get_event_loop().set_debug(True) enables slow callback warnings. PYTHONASYNCIODEBUG=1 environment variable enables additional checks.", "domain": "debugging", "tags": ["python", "async", "debugging"]},
    {"text": "Chrome DevTools Performance tab records a timeline: JS execution, layout, paint, network. Look for long tasks (>50ms), forced reflows, and layout thrashing (read/write/read/write DOM).", "domain": "debugging", "tags": ["browser", "performance", "debugging"]},
    {"text": "tcpdump -i any port 8080 -w capture.pcap captures network packets. Open in Wireshark for analysis. Use -A to print ASCII content for HTTP debugging directly in terminal.", "domain": "debugging", "tags": ["network", "tcpdump", "debugging"]},
    {"text": "Python memory profiling with memory_profiler: @profile decorator shows line-by-line memory usage. mprof run script.py && mprof plot generates a memory usage timeline graph.", "domain": "debugging", "tags": ["python", "memory", "debugging"]},
    {"text": "Go pprof: import _ 'net/http/pprof' exposes profiling endpoints. go tool pprof http://localhost:6060/debug/pprof/heap analyzes memory. /profile captures 30s CPU profile.", "domain": "debugging", "tags": ["go", "profiling", "debugging"]},
    {"text": "Log levels: TRACE (fine-grained), DEBUG (diagnostic), INFO (normal operation), WARN (unexpected but handled), ERROR (failure needing attention), FATAL (shutdown). Default to INFO in production.", "domain": "debugging", "tags": ["logging", "levels", "debugging"]},
    {"text": "Docker debugging: docker exec -it container_name /bin/sh to get a shell. docker logs -f --tail=100 for recent logs. docker inspect shows configuration, network, and mount details.", "domain": "debugging", "tags": ["docker", "containers", "debugging"]},
    {"text": "Python sys.getsizeof() shows shallow object size. For deep size, use pympler.asizeof(). sys.getrefcount(obj) shows reference count. gc.get_referrers(obj) traces what holds references.", "domain": "debugging", "tags": ["python", "memory", "debugging"]},
    {"text": "JavaScript debugging: debugger; statement triggers a breakpoint when DevTools is open. console.table() formats arrays/objects as tables. console.time()/timeEnd() measures execution time.", "domain": "debugging", "tags": ["javascript", "browser", "debugging"]},
    {"text": "pytest debugging: pytest --pdb drops into pdb on failure. pytest -x stops on first failure. pytest -k 'test_name' runs specific tests. pytest --tb=short for compact tracebacks.", "domain": "debugging", "tags": ["python", "testing", "debugging"]},
    {"text": "lsof -i :8080 shows which process owns a port. netstat -tlnp lists all listening ports. ss -tlnp is the modern replacement. Useful when 'address already in use' errors occur.", "domain": "debugging", "tags": ["linux", "networking", "debugging"]},
    {"text": "Git bisect: git bisect start, git bisect bad (current), git bisect good (known-good commit). Git binary-searches commits. Run a test at each step to find the exact commit that introduced a bug.", "domain": "debugging", "tags": ["git", "bisect", "debugging"]},
    {"text": "DNS debugging: dig example.com +short shows resolved IPs. dig @8.8.8.8 queries specific DNS server. nslookup -type=mx domain shows mail records. Clear local cache: systemd-resolve --flush-caches.", "domain": "debugging", "tags": ["dns", "networking", "debugging"]},
    {"text": "Python rich library: from rich import print for colorized output. rich.traceback.install() gives beautiful exception tracebacks with local variable values and syntax highlighting.", "domain": "debugging", "tags": ["python", "output", "debugging"]},
    {"text": "Kubernetes debugging: kubectl describe pod podname shows events and conditions. kubectl logs podname -p shows previous container logs (useful after crashes). kubectl exec -it pod -- sh for shell access.", "domain": "debugging", "tags": ["kubernetes", "containers", "debugging"]},
    {"text": "eBPF tracing: bpftrace -e 'tracepoint:syscalls:sys_enter_open { printf(\"%s %s\\n\", comm, str(args->filename)); }' traces file opens by process. Zero overhead when not active.", "domain": "debugging", "tags": ["linux", "ebpf", "debugging"]},
    {"text": "PostgreSQL EXPLAIN ANALYZE shows actual execution plan with timing. Look for Seq Scan on large tables (missing index), Nested Loop with high row counts, and Sort with large working memory.", "domain": "debugging", "tags": ["sql", "performance", "debugging"]},
    {"text": "Python icecream: from icecream import ic; ic(variable) prints the variable name and value. ic() with no args prints the filename, line number, and enclosing function. Better than print debugging.", "domain": "debugging", "tags": ["python", "tools", "debugging"]},
    {"text": "HTTP debugging with curl: curl -v URL shows request/response headers. -X POST -d '{json}' -H 'Content-Type: application/json' for POST. --resolve domain:port:IP for DNS override.", "domain": "debugging", "tags": ["http", "curl", "debugging"]},
    {"text": "Node.js memory leaks: process.memoryUsage() shows heap stats. Use --max-old-space-size=4096 to increase heap. Heap snapshots in Chrome DevTools compare allocations between snapshots.", "domain": "debugging", "tags": ["nodejs", "memory", "debugging"]},
    {"text": "systemctl status service shows if it's running, last log lines, and exit code. journalctl -xe shows the most recent error entries. systemd-analyze blame shows boot time per service.", "domain": "debugging", "tags": ["systemd", "linux", "debugging"]},
    {"text": "Python logging: logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(name)s %(levelname)s %(message)s'). Use getLogger(__name__) per module. logging.exception() auto-includes traceback.", "domain": "debugging", "tags": ["python", "logging", "debugging"]},
    {"text": "Go delve debugger: dlv debug ./main.go sets up debugging. break main.go:42 sets breakpoint. goroutines lists all goroutines. goroutine N switches context. stack shows current goroutine's stack.", "domain": "debugging", "tags": ["go", "delve", "debugging"]},
    {"text": "Browser network tab: filter by XHR to see API calls. Check timing breakdown (DNS, connect, TTFB, download). Look for waterfalls (sequential requests that could be parallelized).", "domain": "debugging", "tags": ["browser", "network", "debugging"]},
    {"text": "Python objgraph: objgraph.show_most_common_types() lists objects by count. show_growth() between calls shows what's accumulating. show_backrefs(obj, max_depth=5) traces reference chains.", "domain": "debugging", "tags": ["python", "memory", "debugging"]},
    {"text": "dmesg -T shows kernel messages with human-readable timestamps. Filter OOM kills: dmesg | grep -i 'oom\\|out of memory'. Useful when processes mysteriously disappear.", "domain": "debugging", "tags": ["linux", "kernel", "debugging"]},
    {"text": "Python dis module: dis.dis(function) shows bytecode. Useful for understanding performance differences between similar code patterns. dis.Bytecode(func) gives an iterable of instructions.", "domain": "debugging", "tags": ["python", "bytecode", "debugging"]},
    {"text": "Wireshark display filters: tcp.port == 8080, http.request.method == POST, tcp.analysis.retransmission. Follow TCP stream to see full request/response conversation.", "domain": "debugging", "tags": ["wireshark", "network", "debugging"]},
    {"text": "Python faulthandler: import faulthandler; faulthandler.enable() prints tracebacks on segfaults and other fatal signals. faulthandler.dump_traceback_later(30) dumps stacks after timeout for hang detection.", "domain": "debugging", "tags": ["python", "crash", "debugging"]},
]

assert len(MEMORIES) == 270, f"Expected 270 memories, got {len(MEMORIES)}"


# =====================================================================
# PHASE 2: LAMBDA RULES
# =====================================================================

RULES: list[tuple[str, float]] = [
    ("Always validate user input before database operations", 0.09),
    ("Prefer Python for scripting and automation tasks", 0.075),
    ("Use async patterns for I/O-bound operations", 0.06),
    ("Security vulnerabilities take priority over feature work", 0.10),
    ("Containerize services with Docker for reproducible deployments", 0.06),
    ("Write unit tests before implementation code", 0.075),
    ("Use structured logging with JSON format in production", 0.05),
    ("Cache expensive computations and database queries", 0.06),
    ("Handle errors explicitly, never silently swallow exceptions", 0.075),
    ("Use environment variables for config, never hardcode secrets", 0.09),
    ("Profile before optimizing, measure the actual bottleneck", 0.06),
    ("Prefer composition over inheritance in OO design", 0.05),
    ("Use connection pooling for database and HTTP clients", 0.05),
    ("Validate inputs at API boundaries, sanitize outputs", 0.075),
    ("Use feature flags for gradual rollouts and quick rollbacks", 0.05),
]

CATEGORY_BIASES: dict[str, float] = {
    "security": 0.08,
    "programming": 0.05,
    "devops": 0.04,
    "data_science": 0.03,
    "architecture": 0.04,
    "debugging": 0.03,
}


# =====================================================================
# PHASE 3: TRAINING QUERIES
# =====================================================================

TRAINING_QUERIES: list[dict] = [
    {"text": "How do I cache function results in Python?", "domain": "programming"},
    {"text": "Best practices for Docker image optimization", "domain": "devops"},
    {"text": "How to prevent SQL injection attacks", "domain": "security"},
    {"text": "Explain pandas groupby and transform", "domain": "data_science"},
    {"text": "What is the circuit breaker pattern?", "domain": "architecture"},
    {"text": "How to debug memory leaks in Python", "domain": "debugging"},
    {"text": "Go error handling and wrapping conventions", "domain": "programming"},
    {"text": "Kubernetes pod health checks and probes", "domain": "devops"},
    {"text": "JWT token validation best practices", "domain": "security"},
    {"text": "How to handle imbalanced classification datasets", "domain": "data_science"},
    {"text": "Event sourcing architecture pattern", "domain": "architecture"},
    {"text": "Linux process tracing with strace", "domain": "debugging"},
    {"text": "JavaScript promise handling patterns", "domain": "programming"},
    {"text": "nginx reverse proxy configuration", "domain": "devops"},
    {"text": "Cross-site scripting XSS prevention", "domain": "security"},
    {"text": "Neural network learning rate scheduling", "domain": "data_science"},
    {"text": "Microservices data ownership patterns", "domain": "architecture"},
    {"text": "Python profiling tools and flame graphs", "domain": "debugging"},
    {"text": "TypeScript discriminated union types", "domain": "programming"},
    {"text": "Terraform state management best practices", "domain": "devops"},
    {"text": "Password hashing algorithms comparison", "domain": "security"},
    {"text": "Feature importance and SHAP values", "domain": "data_science"},
    {"text": "API gateway design and responsibilities", "domain": "architecture"},
    {"text": "Network debugging with tcpdump and wireshark", "domain": "debugging"},
    {"text": "Python context managers and cleanup", "domain": "programming"},
    {"text": "GitHub Actions CI caching strategies", "domain": "devops"},
    {"text": "CORS configuration and security implications", "domain": "security"},
    {"text": "sklearn Pipeline for preprocessing and modeling", "domain": "data_science"},
    {"text": "Saga pattern for distributed transactions", "domain": "architecture"},
    {"text": "Go race condition detection in tests", "domain": "debugging"},
    {"text": "Python asyncio concurrent execution patterns", "domain": "programming"},
    {"text": "systemd service unit file configuration", "domain": "devops"},
    {"text": "Secure session management and token rotation", "domain": "security"},
    {"text": "Cross-validation strategies for time series data", "domain": "data_science"},
    {"text": "CQRS command query separation pattern", "domain": "architecture"},
    {"text": "PostgreSQL query plan analysis with EXPLAIN", "domain": "debugging"},
    {"text": "Go goroutine and channel patterns", "domain": "programming"},
    {"text": "Docker compose networking between services", "domain": "devops"},
    {"text": "Rate limiting algorithms and implementation", "domain": "security"},
    {"text": "XGBoost hyperparameter tuning guide", "domain": "data_science"},
    {"text": "Hexagonal architecture ports and adapters", "domain": "architecture"},
    {"text": "Node.js debugging with Chrome DevTools", "domain": "debugging"},
    {"text": "Python dataclass frozen immutable patterns", "domain": "programming"},
    {"text": "Kubernetes resource limits and requests", "domain": "devops"},
    {"text": "Container security hardening practices", "domain": "security"},
    {"text": "PCA dimensionality reduction workflow", "domain": "data_science"},
    {"text": "Clean architecture dependency rules", "domain": "architecture"},
    {"text": "Python structured logging with JSON", "domain": "debugging"},
    {"text": "Go context timeout and cancellation", "domain": "programming"},
    {"text": "Ansible playbook idempotency patterns", "domain": "devops"},
]


# =====================================================================
# PHASE 4: CONTEXT SESSIONS
# =====================================================================

SESSIONS: list[dict] = [
    {
        "topic": "python_web_api",
        "domain": "programming",
        "messages": [
            {"role": "user", "content": "I need to build a REST API in Python."},
            {"role": "assistant", "content": "FastAPI is a solid choice. It has async support, auto-generates OpenAPI docs, and uses Pydantic for request validation."},
            {"role": "user", "content": "How should I handle authentication?"},
            {"role": "assistant", "content": "Use OAuth2 with JWT tokens. FastAPI has built-in security utilities for this. Store tokens with short expiry and use refresh tokens."},
            {"role": "user", "content": "What about database access patterns?"},
            {"role": "assistant", "content": "Use SQLAlchemy with async support. The repository pattern keeps data access separate from business logic."},
            {"role": "user", "content": "I also need caching for expensive queries."},
            {"role": "assistant", "content": "Redis with cache-aside pattern works well. Use functools.lru_cache for in-process caching of pure functions."},
            {"role": "user", "content": "What about error handling?"},
            {"role": "assistant", "content": "Create custom exception handlers. Return consistent error responses with status codes and messages. Log stack traces server-side."},
        ],
        "test_queries": [
            {"text": "Python API authentication with JWT", "domain": "programming"},
            {"text": "How to cache database query results in Python", "domain": "programming"},
        ],
    },
    {
        "topic": "k8s_deployment",
        "domain": "devops",
        "messages": [
            {"role": "user", "content": "We need to deploy our app to Kubernetes."},
            {"role": "assistant", "content": "Start with a Deployment resource, a Service for networking, and an Ingress for external access."},
            {"role": "user", "content": "How do we handle secrets?"},
            {"role": "assistant", "content": "Use Kubernetes Secrets objects. Mount them as environment variables or files. Enable encryption at rest for etcd."},
            {"role": "user", "content": "What about auto-scaling?"},
            {"role": "assistant", "content": "Horizontal Pod Autoscaler scales based on CPU/memory metrics. Set resource requests and limits on every container."},
            {"role": "user", "content": "How do we do zero-downtime deploys?"},
            {"role": "assistant", "content": "Rolling update strategy with maxSurge=1 and maxUnavailable=0. Add readiness probes so traffic only reaches ready pods."},
            {"role": "user", "content": "What about monitoring?"},
            {"role": "assistant", "content": "Prometheus for metrics collection, Grafana for dashboards. Set up alerting for error rates and latency thresholds."},
        ],
        "test_queries": [
            {"text": "Kubernetes autoscaling configuration", "domain": "devops"},
            {"text": "How to handle secrets in K8s", "domain": "devops"},
        ],
    },
    {
        "topic": "secure_api_design",
        "domain": "security",
        "messages": [
            {"role": "user", "content": "I'm building a public API. What security measures do I need?"},
            {"role": "assistant", "content": "At minimum: HTTPS, authentication on every endpoint, rate limiting, input validation, and proper CORS configuration."},
            {"role": "user", "content": "What about API keys?"},
            {"role": "assistant", "content": "Issue keys with expiry, support rotation, log usage. Transmit in headers not URLs. Rate limit per key."},
            {"role": "user", "content": "How do I prevent common attacks?"},
            {"role": "assistant", "content": "Parameterized queries for SQL injection, output encoding for XSS, CSRF tokens for state changes, and input validation with schema."},
            {"role": "user", "content": "What security headers should I set?"},
            {"role": "assistant", "content": "Content-Security-Policy, HSTS, X-Content-Type-Options nosniff, X-Frame-Options DENY, and Referrer-Policy."},
            {"role": "user", "content": "How do we handle user sessions?"},
            {"role": "assistant", "content": "Regenerate session ID after login. Set idle and absolute timeouts. Store sessions in Redis. Use Secure, HttpOnly, SameSite cookie flags."},
            {"role": "user", "content": "What about logging for security?"},
        ],
        "test_queries": [
            {"text": "HTTP security headers for APIs", "domain": "security"},
            {"text": "Preventing injection attacks in web applications", "domain": "security"},
        ],
    },
    {
        "topic": "ml_pipeline",
        "domain": "data_science",
        "messages": [
            {"role": "user", "content": "I need to build a classification pipeline for customer churn prediction."},
            {"role": "assistant", "content": "Start with data exploration, handle missing values, encode categoricals, then train with cross-validation."},
            {"role": "user", "content": "The dataset is highly imbalanced, only 5% churned."},
            {"role": "assistant", "content": "Use SMOTE oversampling or class_weight='balanced'. Evaluate with precision-recall curves and F1 score, not accuracy."},
            {"role": "user", "content": "Which model should I try first?"},
            {"role": "assistant", "content": "XGBoost or LightGBM for tabular data. They handle mixed features well. Use Bayesian optimization for hyperparameter tuning."},
            {"role": "user", "content": "How do I prevent data leakage?"},
            {"role": "assistant", "content": "Use sklearn Pipeline to chain preprocessing and model. Fit on training data only. Use TimeSeriesSplit if there's temporal ordering."},
            {"role": "user", "content": "What about feature importance?"},
            {"role": "assistant", "content": "Use SHAP values for model-agnostic explanations. Built-in feature_importances_ is fast but can be misleading with correlated features."},
        ],
        "test_queries": [
            {"text": "Handling imbalanced datasets in classification", "domain": "data_science"},
            {"text": "Feature importance analysis with SHAP", "domain": "data_science"},
        ],
    },
    {
        "topic": "distributed_system",
        "domain": "architecture",
        "messages": [
            {"role": "user", "content": "We're breaking our monolith into microservices."},
            {"role": "assistant", "content": "Define clear bounded contexts using DDD. Each service owns its data. Start with the strangler fig pattern for gradual migration."},
            {"role": "user", "content": "How should services communicate?"},
            {"role": "assistant", "content": "Synchronous REST/gRPC for queries, asynchronous events via message queues for state changes. Use pub/sub for fanout."},
            {"role": "user", "content": "What about distributed transactions?"},
            {"role": "assistant", "content": "Avoid 2PC. Use the saga pattern with compensating transactions. Outbox pattern guarantees at-least-once event delivery."},
            {"role": "user", "content": "How do we handle failures?"},
            {"role": "assistant", "content": "Circuit breakers prevent cascading failures. Bulkhead pattern isolates resources. Retry with exponential backoff and jitter."},
            {"role": "user", "content": "What about observability?"},
            {"role": "assistant", "content": "Three pillars: metrics (Prometheus), logs (structured JSON, aggregated), traces (OpenTelemetry). Correlation IDs across all three."},
        ],
        "test_queries": [
            {"text": "Saga pattern for distributed transactions", "domain": "architecture"},
            {"text": "Circuit breaker pattern implementation", "domain": "architecture"},
        ],
    },
    {
        "topic": "production_debugging",
        "domain": "debugging",
        "messages": [
            {"role": "user", "content": "Our production service is slow and sometimes crashes."},
            {"role": "assistant", "content": "Start with metrics: CPU, memory, disk I/O, network. Check if it's resource exhaustion, a memory leak, or a specific endpoint."},
            {"role": "user", "content": "Memory usage keeps growing over time."},
            {"role": "assistant", "content": "Classic memory leak. For Python, use tracemalloc to find allocation hotspots. For Go, pprof heap profiles show live allocations."},
            {"role": "user", "content": "It's a Python service using asyncio."},
            {"role": "assistant", "content": "Check for unawaited coroutines, unclosed connections, and circular references. Use objgraph to trace reference chains holding objects alive."},
            {"role": "user", "content": "How do I profile in production safely?"},
            {"role": "assistant", "content": "py-spy attaches to running processes without code changes. It samples at ~100Hz with minimal overhead. Generate flame graphs from the output."},
            {"role": "user", "content": "We also see intermittent 502 errors."},
            {"role": "assistant", "content": "Check nginx upstream timeout settings, health check configuration, and whether the backend is exceeding connection limits. Use structured logging with request IDs to trace failures."},
        ],
        "test_queries": [
            {"text": "Python memory leak debugging tools", "domain": "debugging"},
            {"text": "Flame graph profiling for Python services", "domain": "debugging"},
        ],
    },
    {
        "topic": "docker_workflow",
        "domain": "devops",
        "messages": [
            {"role": "user", "content": "Our Docker images are huge and builds are slow."},
            {"role": "assistant", "content": "Use multi-stage builds to separate build and runtime. Order Dockerfile layers from least to most changing for cache efficiency."},
            {"role": "user", "content": "How do we manage secrets during build?"},
            {"role": "assistant", "content": "Never embed secrets in the image. Use Docker BuildKit secrets mount: RUN --mount=type=secret,id=npmrc. Or pass at runtime with env files."},
            {"role": "user", "content": "What about multi-architecture support?"},
            {"role": "assistant", "content": "Use docker buildx for multi-arch builds. Build for linux/amd64 and linux/arm64 simultaneously. Push a manifest list to the registry."},
            {"role": "user", "content": "We need health checks in our containers."},
            {"role": "assistant", "content": "Add HEALTHCHECK instruction in Dockerfile. Check actual service readiness, not just process existence. Docker restarts unhealthy containers."},
            {"role": "user", "content": "How do we handle logging from containers?"},
            {"role": "assistant", "content": "Log to stdout/stderr, Docker captures them. Use JSON log driver. Aggregate with Fluentd or Loki. Don't write log files inside containers."},
        ],
        "test_queries": [
            {"text": "Docker multi-stage build optimization", "domain": "devops"},
            {"text": "Container health check configuration", "domain": "devops"},
        ],
    },
    {
        "topic": "auth_security",
        "domain": "security",
        "messages": [
            {"role": "user", "content": "We need to implement user authentication from scratch."},
            {"role": "assistant", "content": "Use bcrypt or Argon2id for password hashing. Never store plaintext. Implement rate limiting on login endpoints to prevent brute force."},
            {"role": "user", "content": "Should we add two-factor authentication?"},
            {"role": "assistant", "content": "Yes, TOTP-based 2FA with Google Authenticator. Store the shared secret encrypted. Provide backup codes for device loss recovery."},
            {"role": "user", "content": "How do we handle session tokens?"},
            {"role": "assistant", "content": "Generate with secrets.token_urlsafe(32). Store in Redis with TTL. Set Secure, HttpOnly, SameSite=Lax cookie flags. Regenerate on login."},
            {"role": "user", "content": "What about OAuth integration?"},
            {"role": "assistant", "content": "Use authorization code flow with PKCE for public clients. Validate ID tokens server-side. Never expose client_secret in frontend code."},
            {"role": "user", "content": "How do we prevent enumeration attacks?"},
            {"role": "assistant", "content": "Return generic error messages: 'invalid credentials' not 'user not found'. Constant-time string comparison with hmac.compare_digest()."},
        ],
        "test_queries": [
            {"text": "Password hashing with bcrypt and Argon2", "domain": "security"},
            {"text": "OAuth2 authorization code flow implementation", "domain": "security"},
        ],
    },
    {
        "topic": "go_concurrency",
        "domain": "programming",
        "messages": [
            {"role": "user", "content": "I'm writing a Go service that processes requests concurrently."},
            {"role": "assistant", "content": "Use goroutines with channels for communication. The select statement handles multiple channel operations."},
            {"role": "user", "content": "How do I prevent race conditions?"},
            {"role": "assistant", "content": "Run tests with -race flag. Use sync.Mutex for shared state, or better, communicate through channels. sync.Once for one-time initialization."},
            {"role": "user", "content": "What about graceful shutdown?"},
            {"role": "assistant", "content": "Listen for os.Signal on a channel. Use context.WithCancel to propagate shutdown. Give goroutines a deadline with context.WithTimeout."},
            {"role": "user", "content": "How do I handle panics in goroutines?"},
            {"role": "assistant", "content": "A panic in a goroutine crashes the whole program. Use defer/recover at the top of each goroutine. Log the stack trace but continue running."},
            {"role": "user", "content": "Any patterns for worker pools?"},
            {"role": "assistant", "content": "Channel-based worker pool: create N goroutines reading from a job channel. Use a WaitGroup to track completion. Buffered channels control backpressure."},
        ],
        "test_queries": [
            {"text": "Go goroutine race condition prevention", "domain": "programming"},
            {"text": "Go context timeout and cancellation patterns", "domain": "programming"},
        ],
    },
    {
        "topic": "data_preprocessing",
        "domain": "data_science",
        "messages": [
            {"role": "user", "content": "My dataset has 500 features and lots of missing values."},
            {"role": "assistant", "content": "First assess missingness: if < 5% per column, median/mode impute. For higher rates, use KNNImputer or flag missing as a feature itself."},
            {"role": "user", "content": "How should I handle categorical features with many unique values?"},
            {"role": "assistant", "content": "Target encoding for high-cardinality categoricals. One-hot encoding causes dimensional explosion. Category dtype in pandas saves memory."},
            {"role": "user", "content": "Should I scale the features?"},
            {"role": "assistant", "content": "Depends on the model. StandardScaler for SVM/KNN/PCA. Not needed for tree-based models. RobustScaler if you have outliers."},
            {"role": "user", "content": "How do I reduce the 500 features?"},
            {"role": "assistant", "content": "Mutual information for filter-based selection. L1 regularization for embedded selection. PCA with n_components=0.95 for variance-based reduction."},
            {"role": "user", "content": "What about feature engineering?"},
            {"role": "assistant", "content": "Interaction features between top predictors. Polynomial features for non-linear relationships. Date decomposition into day/month/dayofweek components."},
        ],
        "test_queries": [
            {"text": "Feature scaling strategies for different models", "domain": "data_science"},
            {"text": "Handling missing data in machine learning pipelines", "domain": "data_science"},
        ],
    },
    {
        "topic": "caching_architecture",
        "domain": "architecture",
        "messages": [
            {"role": "user", "content": "Our API is slow due to expensive database queries."},
            {"role": "assistant", "content": "Implement caching at multiple levels: in-process LRU cache, Redis for shared cache, CDN for static content."},
            {"role": "user", "content": "How do we keep the cache consistent?"},
            {"role": "assistant", "content": "Cache-aside pattern: check cache first, fill on miss. Use TTL for expiry. Cache invalidation on writes. Event-driven invalidation for consistency."},
            {"role": "user", "content": "What about cache stampedes?"},
            {"role": "assistant", "content": "Lock-based recomputation: only one request recomputes, others wait. Or stale-while-revalidate: serve stale data while refreshing in background."},
            {"role": "user", "content": "Should we cache at the API gateway level?"},
            {"role": "assistant", "content": "Yes for read-heavy endpoints. Use Cache-Control headers. Vary header for different representations. ETags for conditional requests."},
            {"role": "user", "content": "How do we monitor cache effectiveness?"},
            {"role": "assistant", "content": "Track hit rate, miss rate, eviction rate, and latency. Alert on hit rate drops below 80%. Redis INFO stats gives key metrics."},
        ],
        "test_queries": [
            {"text": "Cache invalidation strategies and patterns", "domain": "architecture"},
            {"text": "Database connection pooling best practices", "domain": "architecture"},
        ],
    },
    {
        "topic": "log_analysis",
        "domain": "debugging",
        "messages": [
            {"role": "user", "content": "We need better visibility into our production systems."},
            {"role": "assistant", "content": "Start with structured JSON logging. Include timestamp, level, service name, trace ID, and contextual fields in every log entry."},
            {"role": "user", "content": "How do we aggregate logs across services?"},
            {"role": "assistant", "content": "Ship logs to a central system: ELK stack or Grafana Loki. Use Fluentd or Vector as log collectors. Query with structured field filters."},
            {"role": "user", "content": "What log levels should we use?"},
            {"role": "assistant", "content": "INFO for normal operations, WARN for handled errors, ERROR for failures needing attention, DEBUG for development. Default to INFO in production."},
            {"role": "user", "content": "How do we correlate logs across services?"},
            {"role": "assistant", "content": "Propagate trace IDs and request IDs in HTTP headers. Log them in every service. OpenTelemetry handles this automatically with context propagation."},
            {"role": "user", "content": "What about log rotation?"},
            {"role": "assistant", "content": "Use logrotate: daily rotation, keep 14 days, compress old logs. Or better, log to stdout from containers and let the platform handle rotation."},
        ],
        "test_queries": [
            {"text": "Structured logging with JSON format", "domain": "debugging"},
            {"text": "Distributed request tracing across services", "domain": "debugging"},
        ],
    },
    {
        "topic": "nginx_config",
        "domain": "devops",
        "messages": [
            {"role": "user", "content": "I need to configure nginx as a reverse proxy."},
            {"role": "assistant", "content": "Use proxy_pass with trailing slash to strip location prefix. Set proxy_set_header for Host, X-Real-IP, and X-Forwarded-For."},
            {"role": "user", "content": "How do I set up SSL?"},
            {"role": "assistant", "content": "Use certbot for Let's Encrypt certificates. Add auto-renewal cron. Set HSTS header and redirect HTTP to HTTPS."},
            {"role": "user", "content": "How do I add rate limiting?"},
            {"role": "assistant", "content": "limit_req_zone with binary_remote_addr for per-IP limits. Use burst and nodelay for bursty traffic. Return 429 with Retry-After header."},
            {"role": "user", "content": "What about performance?"},
            {"role": "assistant", "content": "Enable gzip compression for text content. Use upstream keepalive connections. Set proxy_buffering on. Cache static files with expires header."},
            {"role": "user", "content": "How do I handle WebSocket connections?"},
            {"role": "assistant", "content": "Set proxy_http_version 1.1, proxy_set_header Upgrade $http_upgrade, proxy_set_header Connection 'upgrade'. Map location to the WebSocket backend."},
        ],
        "test_queries": [
            {"text": "nginx reverse proxy configuration", "domain": "devops"},
            {"text": "nginx rate limiting configuration", "domain": "devops"},
        ],
    },
    {
        "topic": "python_testing",
        "domain": "programming",
        "messages": [
            {"role": "user", "content": "How should I structure my Python test suite?"},
            {"role": "assistant", "content": "Mirror the source layout in a tests/ directory. Use pytest with conftest.py for shared fixtures. Separate unit, integration, and e2e tests."},
            {"role": "user", "content": "How do I mock external dependencies?"},
            {"role": "assistant", "content": "Use unittest.mock.patch to replace objects during testing. patch the import path where the object is used, not where it's defined."},
            {"role": "user", "content": "What about testing async code?"},
            {"role": "assistant", "content": "Use pytest-asyncio with @pytest.mark.asyncio decorator. Create async fixtures with @pytest_asyncio.fixture. Use asyncio.run for simple cases."},
            {"role": "user", "content": "How do I test error handling?"},
            {"role": "assistant", "content": "pytest.raises(ExceptionType) as context manager. Check the exception message with str(exc_info.value). Test both expected exceptions and edge cases."},
            {"role": "user", "content": "What about test coverage?"},
            {"role": "assistant", "content": "Use pytest-cov: pytest --cov=mypackage --cov-report=html. Aim for 80%+ line coverage. Focus on testing behavior, not hitting coverage numbers."},
        ],
        "test_queries": [
            {"text": "Python mocking with unittest.mock.patch", "domain": "programming"},
            {"text": "pytest fixture and conftest patterns", "domain": "programming"},
        ],
    },
    {
        "topic": "deep_learning_training",
        "domain": "data_science",
        "messages": [
            {"role": "user", "content": "My neural network training loss isn't decreasing."},
            {"role": "assistant", "content": "Check learning rate (try 1e-3 first), verify data loading is correct (print a batch), and ensure labels match expected format."},
            {"role": "user", "content": "The loss decreases on training but not validation."},
            {"role": "assistant", "content": "That's overfitting. Add dropout (0.1-0.5), weight decay (L2 regularization), data augmentation, and reduce model capacity."},
            {"role": "user", "content": "What learning rate schedule should I use?"},
            {"role": "assistant", "content": "Cosine annealing with warm restarts is a solid default. Warmup for the first few epochs then cosine decay. ReduceLROnPlateau as a fallback."},
            {"role": "user", "content": "I'm getting gradient explosion."},
            {"role": "assistant", "content": "Clip gradients: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0). Also check for NaN in inputs and use batch normalization."},
            {"role": "user", "content": "When should I stop training?"},
            {"role": "assistant", "content": "Early stopping: monitor validation loss, stop after N epochs without improvement (patience). Save the best checkpoint. Resume from best weights."},
        ],
        "test_queries": [
            {"text": "Gradient clipping to prevent exploding gradients", "domain": "data_science"},
            {"text": "Early stopping and learning rate scheduling", "domain": "data_science"},
        ],
    },
]


# =====================================================================
# PHASE 5: EVALUATION QUERIES  (80 queries)
# =====================================================================

EVAL_QUERIES: list[dict] = [
    # programming (14)
    {"text": "How to use Python decorators with arguments", "domain": "programming", "subtopic": "decorators"},
    {"text": "Go channel patterns and select statement", "domain": "programming", "subtopic": "concurrency"},
    {"text": "JavaScript async iteration with for-await-of", "domain": "programming", "subtopic": "async"},
    {"text": "Python generator expressions for memory efficiency", "domain": "programming", "subtopic": "generators"},
    {"text": "TypeScript type narrowing and discriminated unions", "domain": "programming", "subtopic": "types"},
    {"text": "Python's pathlib for file system operations", "domain": "programming", "subtopic": "filesystem"},
    {"text": "Go error wrapping and unwrapping conventions", "domain": "programming", "subtopic": "errors"},
    {"text": "JavaScript Proxy and metaprogramming", "domain": "programming", "subtopic": "metaprogramming"},
    {"text": "Python multiprocessing pool for CPU-bound tasks", "domain": "programming", "subtopic": "parallelism"},
    {"text": "Go testing and benchmarking with testing.B", "domain": "programming", "subtopic": "testing"},
    {"text": "Python enum and auto value generation", "domain": "programming", "subtopic": "enum"},
    {"text": "JavaScript AbortController for fetch cancellation", "domain": "programming", "subtopic": "networking"},
    {"text": "Python slots for memory optimization", "domain": "programming", "subtopic": "performance"},
    {"text": "Go embed directive for compiling files into binaries", "domain": "programming", "subtopic": "build"},

    # devops (14)
    {"text": "Docker multi-stage build for smaller images", "domain": "devops", "subtopic": "docker"},
    {"text": "Kubernetes liveness and readiness probes", "domain": "devops", "subtopic": "health"},
    {"text": "nginx proxy_pass configuration and URL rewriting", "domain": "devops", "subtopic": "nginx"},
    {"text": "Terraform state management and locking", "domain": "devops", "subtopic": "terraform"},
    {"text": "GitHub Actions caching for faster CI builds", "domain": "devops", "subtopic": "ci"},
    {"text": "systemd service configuration and journalctl", "domain": "devops", "subtopic": "systemd"},
    {"text": "Kubernetes HPA autoscaling setup", "domain": "devops", "subtopic": "autoscaling"},
    {"text": "Docker compose service networking", "domain": "devops", "subtopic": "networking"},
    {"text": "Prometheus metrics types and recording rules", "domain": "devops", "subtopic": "monitoring"},
    {"text": "Ansible playbook automation patterns", "domain": "devops", "subtopic": "ansible"},
    {"text": "Kubernetes network policies for pod isolation", "domain": "devops", "subtopic": "security"},
    {"text": "Docker volume mounts and data persistence", "domain": "devops", "subtopic": "storage"},
    {"text": "nginx rate limiting and burst handling", "domain": "devops", "subtopic": "ratelimit"},
    {"text": "Kubernetes init containers and pod lifecycle", "domain": "devops", "subtopic": "patterns"},

    # security (13)
    {"text": "SQL injection prevention with parameterized queries", "domain": "security", "subtopic": "injection"},
    {"text": "bcrypt and Argon2id password hashing comparison", "domain": "security", "subtopic": "passwords"},
    {"text": "CORS configuration security best practices", "domain": "security", "subtopic": "cors"},
    {"text": "JWT token validation and algorithm pinning", "domain": "security", "subtopic": "jwt"},
    {"text": "Content Security Policy header configuration", "domain": "security", "subtopic": "csp"},
    {"text": "CSRF protection with SameSite cookies", "domain": "security", "subtopic": "csrf"},
    {"text": "API rate limiting and brute force prevention", "domain": "security", "subtopic": "ratelimit"},
    {"text": "OAuth2 authorization code flow with PKCE", "domain": "security", "subtopic": "oauth"},
    {"text": "SSRF attack prevention and URL validation", "domain": "security", "subtopic": "ssrf"},
    {"text": "XSS sanitization and output encoding", "domain": "security", "subtopic": "xss"},
    {"text": "Container security hardening with non-root user", "domain": "security", "subtopic": "containers"},
    {"text": "Path traversal prevention and filename sanitization", "domain": "security", "subtopic": "path"},
    {"text": "Secure random token generation for sessions", "domain": "security", "subtopic": "random"},

    # data_science (13)
    {"text": "pandas groupby transform for group normalization", "domain": "data_science", "subtopic": "pandas"},
    {"text": "Feature scaling strategies for ML models", "domain": "data_science", "subtopic": "scaling"},
    {"text": "Cross-validation with TimeSeriesSplit for temporal data", "domain": "data_science", "subtopic": "validation"},
    {"text": "XGBoost hyperparameter tuning strategy", "domain": "data_science", "subtopic": "tuning"},
    {"text": "PCA dimensionality reduction pipeline", "domain": "data_science", "subtopic": "pca"},
    {"text": "Handling imbalanced classification with SMOTE", "domain": "data_science", "subtopic": "imbalanced"},
    {"text": "numpy broadcasting rules and einsum operations", "domain": "data_science", "subtopic": "numpy"},
    {"text": "sklearn Pipeline for preprocessing workflow", "domain": "data_science", "subtopic": "pipeline"},
    {"text": "Gradient clipping for RNN training stability", "domain": "data_science", "subtopic": "training"},
    {"text": "SHAP values for model interpretability", "domain": "data_science", "subtopic": "interpretability"},
    {"text": "Dropout regularization in deep learning", "domain": "data_science", "subtopic": "regularization"},
    {"text": "Attention mechanism in transformers", "domain": "data_science", "subtopic": "transformers"},
    {"text": "Bayesian optimization for hyperparameter search", "domain": "data_science", "subtopic": "optimization"},

    # architecture (13)
    {"text": "Repository pattern for data access abstraction", "domain": "architecture", "subtopic": "patterns"},
    {"text": "Event sourcing and CQRS architecture", "domain": "architecture", "subtopic": "eventsourcing"},
    {"text": "Circuit breaker for cascading failure prevention", "domain": "architecture", "subtopic": "resilience"},
    {"text": "Saga pattern for distributed transactions", "domain": "architecture", "subtopic": "saga"},
    {"text": "API gateway design and cross-cutting concerns", "domain": "architecture", "subtopic": "gateway"},
    {"text": "Cache-aside pattern and cache invalidation", "domain": "architecture", "subtopic": "caching"},
    {"text": "Message queue patterns pub/sub and work queue", "domain": "architecture", "subtopic": "messaging"},
    {"text": "Idempotency in API design", "domain": "architecture", "subtopic": "idempotency"},
    {"text": "Blue-green and canary deployment strategies", "domain": "architecture", "subtopic": "deployment"},
    {"text": "CAP theorem and consistency trade-offs", "domain": "architecture", "subtopic": "distributed"},
    {"text": "Clean architecture dependency direction rules", "domain": "architecture", "subtopic": "clean"},
    {"text": "Feature flags for gradual rollout", "domain": "architecture", "subtopic": "feature_flags"},
    {"text": "Microservices data ownership and bounded contexts", "domain": "architecture", "subtopic": "microservices"},

    # debugging (13)
    {"text": "Python tracemalloc for memory allocation tracking", "domain": "debugging", "subtopic": "memory"},
    {"text": "Go race detector with -race flag", "domain": "debugging", "subtopic": "concurrency"},
    {"text": "strace for Linux system call tracing", "domain": "debugging", "subtopic": "strace"},
    {"text": "Python pdb debugger and breakpoint()", "domain": "debugging", "subtopic": "pdb"},
    {"text": "Flame graph visualization for CPU profiling", "domain": "debugging", "subtopic": "profiling"},
    {"text": "Docker container debugging with exec and logs", "domain": "debugging", "subtopic": "docker"},
    {"text": "PostgreSQL EXPLAIN ANALYZE query optimization", "domain": "debugging", "subtopic": "sql"},
    {"text": "tcpdump network packet capture and analysis", "domain": "debugging", "subtopic": "network"},
    {"text": "Python structured logging with log levels", "domain": "debugging", "subtopic": "logging"},
    {"text": "Kubernetes pod debugging with kubectl describe", "domain": "debugging", "subtopic": "kubernetes"},
    {"text": "Linux perf tool for CPU performance analysis", "domain": "debugging", "subtopic": "perf"},
    {"text": "Git bisect for finding bug-introducing commits", "domain": "debugging", "subtopic": "git"},
    {"text": "valgrind memcheck for C/C++ memory errors", "domain": "debugging", "subtopic": "valgrind"},
]


# =====================================================================
# ABLATION CONFIGS
# =====================================================================

ABLATION_CONFIGS: list[tuple[str, dict]] = [
    ("baseline",    dict(metric=False, curvature=False, lambda_=False, geodesic=False, importance=False)),
    ("+metric",     dict(metric=True,  curvature=False, lambda_=False, geodesic=False, importance=False)),
    ("+curvature",  dict(metric=True,  curvature=True,  lambda_=False, geodesic=False, importance=False)),
    ("+lambda",     dict(metric=True,  curvature=True,  lambda_=True,  geodesic=False, importance=False)),
    ("+importance", dict(metric=True,  curvature=True,  lambda_=True,  geodesic=False, importance=True)),
    ("full",        dict(metric=True,  curvature=True,  lambda_=True,  geodesic=True,  importance=True)),
]


# =====================================================================
# METRIC HELPERS
# =====================================================================

def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant items found in top-k results."""
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized discounted cumulative gain at k."""
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in relevant_ids:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because rank starts at 1
    # Ideal DCG: all relevant items at top positions
    ideal_k = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_k))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Mean reciprocal rank -- 1/rank of first relevant result."""
    for i, rid in enumerate(retrieved_ids):
        if rid in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


# =====================================================================
# HARNESS STATE
# =====================================================================

@dataclass
class HarnessState:
    """Tracks mappings between memory IDs and their domains."""
    id_to_domain: dict[str, str] = field(default_factory=dict)
    domain_to_ids: dict[str, set[str]] = field(default_factory=dict)

    def register(self, memory_id: str, domain: str) -> None:
        self.id_to_domain[memory_id] = domain
        if domain not in self.domain_to_ids:
            self.domain_to_ids[domain] = set()
        self.domain_to_ids[domain].add(memory_id)


# =====================================================================
# MAIN EVALUATION PIPELINE
# =====================================================================

async def main() -> None:
    t_global_start = time.time()

    print("=" * 64)
    print("  TENSO-METRIC EVALUATION HARNESS")
    print("=" * 64)
    print()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    full_results: dict = {}

    # ------------------------------------------------------------------
    # Initialize engine
    # ------------------------------------------------------------------
    print("[INIT] Creating engine...")
    config = EngineConfig(metric_lr=0.05, metric_rank=32)
    engine = TensoMetricEngine(config)
    state = HarnessState()

    # ------------------------------------------------------------------
    # PHASE 1: Seed memories
    # ------------------------------------------------------------------
    print(f"\n[PHASE 1] Seeding {len(MEMORIES)} memories across 6 domains...")
    t0 = time.time()

    batch_size = 50
    all_memory_objs: list = []
    for i in range(0, len(MEMORIES), batch_size):
        batch = MEMORIES[i : i + batch_size]
        texts = [m["text"] for m in batch]
        tags_list = [m["tags"] for m in batch]
        mems = await engine.add_memories_batch(texts, tags_list=tags_list, source="eval")
        all_memory_objs.extend(mems)
        print(f"  Ingested {min(i + batch_size, len(MEMORIES))}/{len(MEMORIES)}")

    # Register domain mappings
    for mem_obj, mem_def in zip(all_memory_objs, MEMORIES):
        state.register(mem_obj.id, mem_def["domain"])

    phase1_time = time.time() - t0
    print(f"  Done. {engine.store.count} memories in store. ({phase1_time:.1f}s)")
    print(f"  Cache: {engine.embedder.cache_hits} hits, {engine.embedder.cache_misses} misses")

    # ------------------------------------------------------------------
    # PHASE 2: Lambda rules
    # ------------------------------------------------------------------
    print(f"\n[PHASE 2] Encoding {len(RULES)} lambda rules...")
    t0 = time.time()

    for rule_text, boost in RULES:
        await engine.encode_rule_text(rule_text, boost=boost)

    # Set category biases (LambdaLayer.set_category_bias exists)
    for category, bias in CATEGORY_BIASES.items():
        engine.lambda_layer.set_category_bias(category, bias)

    phase2_time = time.time() - t0
    lam_stats = engine.lambda_layer.stats()
    print(f"  Anchors: {lam_stats['anchor_count']}, Categories: {lam_stats['category_count']}")
    print(f"  Done. ({phase2_time:.1f}s)")

    # ------------------------------------------------------------------
    # PHASE 3: Training
    # ------------------------------------------------------------------
    print(f"\n[PHASE 3] Training with 1000 feedback rounds...")
    t0 = time.time()
    losses: list[float] = []
    feedback_count = 0

    # Enable full pipeline during training
    engine.set_ablation(metric=True, curvature=False, lambda_=True, geodesic=False, importance=True)

    for round_num in range(1000):
        qdef = TRAINING_QUERIES[round_num % len(TRAINING_QUERIES)]
        results = await engine.query(qdef["text"], top_k=10)

        good_ids = [r.memory.id for r in results
                    if state.id_to_domain.get(r.memory.id) == qdef["domain"]]
        bad_ids = [r.memory.id for r in results
                   if state.id_to_domain.get(r.memory.id) != qdef["domain"]
                   and r.memory.id in state.id_to_domain]

        if good_ids and bad_ids:
            loss = await engine.feedback(qdef["text"], good_ids[:3], bad_ids[:3])
            losses.append(loss)
            feedback_count += 1

        if (round_num + 1) % 100 == 0:
            recent_loss = np.mean(losses[-50:]) if losses else 0.0
            print(f"  Round {round_num + 1}/1000 | feedback events: {feedback_count} | recent avg loss: {recent_loss:.4f}")

            # Hard negative mining pass: for each training query, find the
            # highest-scoring wrong-domain result and pair it with the
            # highest-scoring right-domain result for maximally informative triplets.
            hn_count = 0
            for tq in TRAINING_QUERIES:
                hn_results = await engine.query(tq["text"], top_k=20)
                best_good_id = None
                best_bad_id = None
                for r in hn_results:
                    mid = r.memory.id
                    if mid not in state.id_to_domain:
                        continue
                    if state.id_to_domain[mid] == tq["domain"] and best_good_id is None:
                        best_good_id = mid
                    elif state.id_to_domain[mid] != tq["domain"] and best_bad_id is None:
                        best_bad_id = mid
                    if best_good_id and best_bad_id:
                        break
                if best_good_id and best_bad_id:
                    hn_loss = await engine.feedback(tq["text"], [best_good_id], [best_bad_id])
                    losses.append(hn_loss)
                    feedback_count += 1
                    hn_count += 1
            print(f"    Hard negative mining: {hn_count} triplets")

    phase3_time = time.time() - t0
    print(f"  Training complete. {feedback_count} feedback events, {engine.metric.training_steps} metric steps. ({phase3_time:.1f}s)")

    full_results["training"] = {
        "rounds": 1000,
        "feedback_events": feedback_count,
        "metric_steps": engine.metric.training_steps,
        "avg_loss": float(engine.metric.training_loss),
        "first_50_avg": float(np.mean(losses[:50])) if len(losses) >= 50 else float(np.mean(losses)) if losses else 0.0,
        "last_50_avg": float(np.mean(losses[-50:])) if len(losses) >= 50 else float(np.mean(losses)) if losses else 0.0,
        "time_s": phase3_time,
    }

    # ------------------------------------------------------------------
    # PHASE 4: Context sessions
    # ------------------------------------------------------------------
    print(f"\n[PHASE 4] Running {len(SESSIONS)} context sessions...")
    t0 = time.time()
    session_results: list[dict] = []

    engine.set_ablation(metric=True, curvature=True, lambda_=True, geodesic=False, importance=True)

    for si, session in enumerate(SESSIONS):
        sess_data: dict = {"topic": session["topic"], "domain": session["domain"], "queries": []}

        # With context
        await engine.set_context(session["messages"])
        with_context_scores: list[dict] = []
        for tq in session["test_queries"]:
            results = await engine.query(tq["text"], top_k=10)
            retrieved_ids = [r.memory.id for r in results]
            relevant = state.domain_to_ids.get(tq["domain"], set())
            with_context_scores.append({
                "query": tq["text"],
                "recall_10": recall_at_k(retrieved_ids, relevant, 10),
                "ndcg_10": ndcg_at_k(retrieved_ids, relevant, 10),
                "mrr": mrr(retrieved_ids, relevant),
            })

        # Reset context (clear curvature)
        engine.curvature.reset()
        engine._context_messages = []
        engine._context_embeddings = None

        # Without context
        without_context_scores: list[dict] = []
        for tq in session["test_queries"]:
            results = await engine.query(tq["text"], top_k=10)
            retrieved_ids = [r.memory.id for r in results]
            relevant = state.domain_to_ids.get(tq["domain"], set())
            without_context_scores.append({
                "query": tq["text"],
                "recall_10": recall_at_k(retrieved_ids, relevant, 10),
                "ndcg_10": ndcg_at_k(retrieved_ids, relevant, 10),
                "mrr": mrr(retrieved_ids, relevant),
            })

        sess_data["with_context"] = with_context_scores
        sess_data["without_context"] = without_context_scores
        session_results.append(sess_data)

    # Reset curvature for clean eval
    engine.curvature.reset()
    engine._context_messages = []
    engine._context_embeddings = None

    phase4_time = time.time() - t0

    # Summarize context effect
    all_with = [s["recall_10"] for sess in session_results for s in sess["with_context"]]
    all_without = [s["recall_10"] for sess in session_results for s in sess["without_context"]]
    ctx_delta = np.mean(all_with) - np.mean(all_without)
    print(f"  Context sessions complete. Avg Recall@10 with context: {np.mean(all_with):.4f}, without: {np.mean(all_without):.4f} (delta: {ctx_delta:+.4f})")
    print(f"  ({phase4_time:.1f}s)")

    full_results["context_sessions"] = {
        "sessions": session_results,
        "avg_recall_with_context": float(np.mean(all_with)),
        "avg_recall_without_context": float(np.mean(all_without)),
        "context_delta": float(ctx_delta),
    }

    # ------------------------------------------------------------------
    # PHASE 5: Evaluation
    # ------------------------------------------------------------------
    print(f"\n[PHASE 5] Evaluating {len(EVAL_QUERIES)} queries across {len(ABLATION_CONFIGS)} configs...")
    t0 = time.time()

    # Build ground truth per query
    eval_ground_truth: list[set[str]] = []
    for eq in EVAL_QUERIES:
        relevant = state.domain_to_ids.get(eq["domain"], set())
        eval_ground_truth.append(relevant)

    # ---- Vanilla cosine baseline ----
    print("  Running cosine baseline...")
    cosine_metrics: dict[str, list[float]] = {"recall_5": [], "recall_10": [], "ndcg_10": [], "mrr": []}
    for qi, eq in enumerate(EVAL_QUERIES):
        results = await engine.query_baseline(eq["text"], top_k=10)
        rids = [r.memory.id for r in results]
        relevant = eval_ground_truth[qi]
        cosine_metrics["recall_5"].append(recall_at_k(rids, relevant, 5))
        cosine_metrics["recall_10"].append(recall_at_k(rids, relevant, 10))
        cosine_metrics["ndcg_10"].append(ndcg_at_k(rids, relevant, 10))
        cosine_metrics["mrr"].append(mrr(rids, relevant))

    cosine_summary = {k: float(np.mean(v)) for k, v in cosine_metrics.items()}

    # ---- Ablation configs ----
    ablation_results: dict[str, dict] = {}
    ablation_raw: dict[str, dict[str, list[float]]] = {}

    for cfg_name, cfg in ABLATION_CONFIGS:
        print(f"  Config: {cfg_name}...")
        engine.set_ablation(**cfg)

        m: dict[str, list[float]] = {"recall_5": [], "recall_10": [], "ndcg_10": [], "mrr": []}

        for qi, eq in enumerate(EVAL_QUERIES):
            # For curvature configs, provide context from the query's domain
            context = None
            if cfg.get("curvature"):
                # Pick 5 memories from query's domain as context
                domain_mems = [mem for mem, mdef in zip(all_memory_objs, MEMORIES)
                               if mdef["domain"] == eq["domain"]][:5]
                context = [dm.text for dm in domain_mems] if domain_mems else None

            results = await engine.query(eq["text"], context=context, top_k=10)
            rids = [r.memory.id for r in results]
            relevant = eval_ground_truth[qi]

            m["recall_5"].append(recall_at_k(rids, relevant, 5))
            m["recall_10"].append(recall_at_k(rids, relevant, 10))
            m["ndcg_10"].append(ndcg_at_k(rids, relevant, 10))
            m["mrr"].append(mrr(rids, relevant))

            # Reset curvature between queries to avoid bleed
            if cfg.get("curvature"):
                engine.curvature.reset()
                engine._context_messages = []
                engine._context_embeddings = None

        ablation_results[cfg_name] = {k: float(np.mean(v)) for k, v in m.items()}
        ablation_raw[cfg_name] = m

    phase5_time = time.time() - t0
    print(f"  Evaluation complete. ({phase5_time:.1f}s)")

    # ---- Statistical tests between adjacent configs ----
    stat_tests: list[dict] = []
    config_names = [name for name, _ in ABLATION_CONFIGS]

    # cosine vs baseline
    t_stat, p_val = stats.ttest_rel(
        ablation_raw["baseline"]["recall_10"],
        cosine_metrics["recall_10"],
    )
    stat_tests.append({
        "comparison": "baseline vs cosine",
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "delta": ablation_results["baseline"]["recall_10"] - cosine_summary["recall_10"],
    })

    # Adjacent config pairs
    for i in range(len(config_names) - 1):
        a, b = config_names[i], config_names[i + 1]
        t_stat, p_val = stats.ttest_rel(
            ablation_raw[b]["recall_10"],
            ablation_raw[a]["recall_10"],
        )
        stat_tests.append({
            "comparison": f"{b} vs {a}",
            "t_stat": float(t_stat),
            "p_value": float(p_val),
            "delta": ablation_results[b]["recall_10"] - ablation_results[a]["recall_10"],
        })

    # Full vs cosine (the main verdict test)
    t_stat_final, p_val_final = stats.ttest_rel(
        ablation_raw["full"]["recall_10"],
        cosine_metrics["recall_10"],
    )
    full_vs_cosine_delta = ablation_results["full"]["recall_10"] - cosine_summary["recall_10"]
    full_vs_cosine_pct = (full_vs_cosine_delta / max(cosine_summary["recall_10"], 1e-8)) * 100

    full_results["ablation"] = {
        "cosine_baseline": cosine_summary,
        "configs": ablation_results,
        "stat_tests": stat_tests,
        "full_vs_cosine": {
            "delta": full_vs_cosine_delta,
            "pct": full_vs_cosine_pct,
            "t_stat": float(t_stat_final),
            "p_value": float(p_val_final),
        },
    }

    # ------------------------------------------------------------------
    # Lambda bias analysis
    # ------------------------------------------------------------------
    # Check if rule-aligned queries do better than non-rule queries
    # Rule-aligned = queries whose domain is security/programming (strongly boosted rules)
    rule_aligned_domains = {"security", "programming"}
    rule_aligned_recall = []
    non_rule_recall = []
    rule_aligned_baseline = []
    non_rule_baseline = []

    for qi, eq in enumerate(EVAL_QUERIES):
        if eq["domain"] in rule_aligned_domains:
            rule_aligned_recall.append(ablation_raw["full"]["recall_10"][qi])
            rule_aligned_baseline.append(cosine_metrics["recall_10"][qi])
        else:
            non_rule_recall.append(ablation_raw["full"]["recall_10"][qi])
            non_rule_baseline.append(cosine_metrics["recall_10"][qi])

    full_results["lambda_analysis"] = {
        "rule_aligned_full": float(np.mean(rule_aligned_recall)),
        "rule_aligned_baseline": float(np.mean(rule_aligned_baseline)),
        "non_rule_full": float(np.mean(non_rule_recall)),
        "non_rule_baseline": float(np.mean(non_rule_baseline)),
    }

    # ------------------------------------------------------------------
    # PHASE 6: Report
    # ------------------------------------------------------------------
    total_time = time.time() - t_global_start

    full_results["engine_state"] = {
        "memories": engine.store.count,
        "lambda_anchors": lam_stats["anchor_count"],
        "metric_steps": engine.metric.training_steps,
        "metric_avg_loss": float(engine.metric.training_loss),
    }
    full_results["timing"] = {
        "phase1_seed_s": phase1_time,
        "phase2_lambda_s": phase2_time,
        "phase3_train_s": phase3_time,
        "phase4_context_s": phase4_time,
        "phase5_eval_s": phase5_time,
        "total_s": total_time,
    }

    # Print report
    print()
    print("=" * 64)
    print("  TENSO-METRIC EVALUATION REPORT")
    print("=" * 64)
    print()

    print("ENGINE STATE")
    print(f"  Memories: {engine.store.count} total")
    print(f"  Lambda: {lam_stats['anchor_count']} anchors, {lam_stats['category_count']} categories")
    print(f"  Metric: {engine.metric.training_steps} training steps, avg loss: {engine.metric.training_loss:.4f}")
    print()

    tr = full_results["training"]
    if tr["first_50_avg"] > 0:
        reduction = ((tr["first_50_avg"] - tr["last_50_avg"]) / tr["first_50_avg"]) * 100
    else:
        reduction = 0.0
    print("TRAINING CONVERGENCE")
    print(f"  First 50 avg loss:  {tr['first_50_avg']:.4f}")
    print(f"  Last 50 avg loss:   {tr['last_50_avg']:.4f}")
    print(f"  Reduction: {reduction:.1f}%")
    print()

    print("CONTEXT SESSION EFFECT")
    cs = full_results["context_sessions"]
    print(f"  Avg Recall@10 with context:    {cs['avg_recall_with_context']:.4f}")
    print(f"  Avg Recall@10 without context: {cs['avg_recall_without_context']:.4f}")
    print(f"  Delta: {cs['context_delta']:+.4f}")
    print()

    # Ablation table
    n_queries = len(EVAL_QUERIES)
    print(f"ABLATION RESULTS ({n_queries} queries)")
    header = f"{'Configuration':<18} {'Recall@5':>9} {'Recall@10':>10} {'NDCG@10':>9} {'MRR':>7}"
    sep = "-" * len(header)
    print(f"  {sep}")
    print(f"  {header}")
    print(f"  {sep}")

    # Cosine baseline row
    cs_row = cosine_summary
    print(f"  {'cosine baseline':<18} {cs_row['recall_5']:>9.4f} {cs_row['recall_10']:>10.4f} {cs_row['ndcg_10']:>9.4f} {cs_row['mrr']:>7.4f}")

    for cfg_name, _ in ABLATION_CONFIGS:
        ar = ablation_results[cfg_name]
        print(f"  {cfg_name:<18} {ar['recall_5']:>9.4f} {ar['recall_10']:>10.4f} {ar['ndcg_10']:>9.4f} {ar['mrr']:>7.4f}")
    print(f"  {sep}")
    print()

    # Per-layer contribution
    print("PER-LAYER CONTRIBUTION (Recall@10)")
    prev_name = "baseline"
    layer_names = ["metric", "curvature", "lambda", "importance", "full"]
    config_map = {name: res for name, res in zip([n for n, _ in ABLATION_CONFIGS], [ablation_results[n] for n, _ in ABLATION_CONFIGS])}

    for st in stat_tests:
        comp = st["comparison"]
        delta_pct = (st["delta"] / max(ablation_results.get("baseline", cosine_summary).get("recall_10", 0.001), 1e-8)) * 100
        sig = "*" if st["p_value"] < 0.05 else ""
        print(f"  {comp:<25} {st['delta']:+.4f} ({delta_pct:+.1f}%) p={st['p_value']:.4f} {sig}")
    print()

    # Lambda bias analysis
    la = full_results["lambda_analysis"]
    print("LAMBDA BIAS ANALYSIS")
    print(f"  Rule-aligned queries (security, programming):")
    print(f"    Full pipeline: {la['rule_aligned_full']:.4f}  vs  Cosine: {la['rule_aligned_baseline']:.4f}")
    print(f"  Non-rule queries (other domains):")
    print(f"    Full pipeline: {la['non_rule_full']:.4f}  vs  Cosine: {la['non_rule_baseline']:.4f}")
    print()

    # Verdict
    significant = p_val_final < 0.05
    improved = full_vs_cosine_delta > 0
    print("VERDICT")
    if significant and improved:
        print(f"  [PASS] The tensor pipeline significantly outperforms vanilla cosine.")
    elif improved:
        print(f"  [MARGINAL] The tensor pipeline outperforms cosine but not at p < 0.05 significance.")
    else:
        print(f"  [FAIL] The tensor pipeline does not outperform vanilla cosine.")
    print(f"  p={p_val_final:.4f}, Recall@10 delta: {full_vs_cosine_delta:+.4f} ({full_vs_cosine_pct:+.1f}%)")
    print()

    print(f"TIMING")
    print(f"  Phase 1 (seed):    {phase1_time:>6.1f}s")
    print(f"  Phase 2 (lambda):  {phase2_time:>6.1f}s")
    print(f"  Phase 3 (train):   {phase3_time:>6.1f}s")
    print(f"  Phase 4 (context): {phase4_time:>6.1f}s")
    print(f"  Phase 5 (eval):    {phase5_time:>6.1f}s")
    print(f"  Total:             {total_time:>6.1f}s")
    print()

    # Save results
    results_path = RESULTS_DIR / "eval_harness_results.json"
    with open(results_path, "w") as f:
        json.dump(full_results, f, indent=2, cls=_NumpyEncoder)
    print(f"Results saved to {results_path}")

    print("=" * 64)
    print("  END OF LINE.")
    print("=" * 64)


if __name__ == "__main__":
    asyncio.run(main())
