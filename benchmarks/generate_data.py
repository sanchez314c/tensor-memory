"""
Synthetic benchmark data generator for Tenso-Metric retrieval system.

Generates 5,000 synthetic memories across 8 topic clusters,
test queries with ground truth, bridge queries for geodesic path testing,
and adversarial triplets for metric training.

Usage:
    python benchmarks/generate_data.py
"""

import json
import os
import random
from pathlib import Path
from typing import Any

SEED = 42
MEMORIES_PER_TOPIC = 625
NUM_TOPICS = 8
TOTAL_MEMORIES = MEMORIES_PER_TOPIC * NUM_TOPICS  # 5000
NUM_BRIDGE_MEMORIES = 50
QUERIES_PER_TOPIC = 50
NUM_BRIDGE_QUERIES = 20
NUM_ADVERSARIAL_TRIPLETS = 200

DATA_DIR = Path(__file__).parent.parent / "data"

# ---------------------------------------------------------------------------
# Topic definitions
# ---------------------------------------------------------------------------

TOPIC_META = {
    "python": {
        "name": "Python Programming",
        "description": "Python language features, libraries, frameworks, and best practices",
        "subtopics": [
            "classes", "decorators", "async", "packaging", "typing",
            "testing", "web_frameworks", "data_structures",
        ],
    },
    "ml": {
        "name": "Machine Learning",
        "description": "Machine learning algorithms, neural networks, training, and optimization",
        "subtopics": [
            "training_loops", "loss_functions", "architectures", "transformers",
            "cnns", "optimization", "regularization", "evaluation",
        ],
    },
    "sysadmin": {
        "name": "System Administration",
        "description": "Linux system administration, networking, containers, and infrastructure",
        "subtopics": [
            "networking", "systemd", "firewalls", "docker",
            "monitoring", "ssh", "dns", "load_balancing",
        ],
    },
    "physics": {
        "name": "Physics",
        "description": "Classical and modern physics concepts and phenomena",
        "subtopics": [
            "mechanics", "thermodynamics", "electromagnetism", "quantum",
            "relativity", "optics", "waves", "nuclear",
        ],
    },
    "cooking": {
        "name": "Cooking",
        "description": "Culinary techniques, ingredients, recipes, and food science",
        "subtopics": [
            "techniques", "ingredients", "recipes", "baking",
            "fermentation", "knife_skills", "sauces", "preservation",
        ],
    },
    "music": {
        "name": "Music",
        "description": "Music theory, instruments, production, and performance",
        "subtopics": [
            "theory", "instruments", "production", "mixing",
            "scales", "chords", "rhythm", "genres",
        ],
    },
    "finance": {
        "name": "Finance",
        "description": "Financial markets, investment, risk management, and accounting",
        "subtopics": [
            "markets", "portfolios", "risk_management", "options",
            "bonds", "valuation", "accounting", "regulation",
        ],
    },
    "medicine": {
        "name": "Medicine",
        "description": "Medical science, anatomy, diagnostics, and clinical practice",
        "subtopics": [
            "anatomy", "pharmacology", "diagnostics", "surgery",
            "pathology", "immunology", "neurology", "cardiology",
        ],
    },
}

# ---------------------------------------------------------------------------
# Memory templates -- each topic has many unique snippets
# ---------------------------------------------------------------------------

PYTHON_MEMORIES = [
    # classes
    "Python classes use __init__ to initialize instance attributes. The self parameter refers to the current instance. Class variables are shared across all instances while instance variables are unique to each object.",
    "Inheritance in Python lets a child class reuse methods from a parent. Use super().__init__() to call the parent constructor. Multiple inheritance follows the Method Resolution Order (MRO) using C3 linearization.",
    "Abstract base classes in Python are defined using the abc module. Decorate methods with @abstractmethod to force subclasses to implement them. You cannot instantiate an abstract class directly.",
    "Dataclasses reduce boilerplate for classes that mainly store data. The @dataclass decorator auto-generates __init__, __repr__, and __eq__. Add frozen=True to make instances immutable.",
    "Python's __slots__ restricts which attributes an instance can have. This saves memory by avoiding the per-instance __dict__. Slotted classes are also slightly faster for attribute access.",
    "Metaclasses control class creation in Python. The type() function is the default metaclass. Custom metaclasses override __new__ or __init_subclass__ to inject behavior at class definition time.",
    "Class methods receive the class as the first argument instead of the instance. Use @classmethod to define alternative constructors like MyClass.from_json(data). Static methods receive neither class nor instance.",
    "Property descriptors in Python manage attribute access with getter, setter, and deleter methods. The descriptor protocol relies on __get__, __set__, and __delete__ dunder methods on the descriptor object.",
    "Mixin classes provide reusable methods without being instantiated directly. A JSONSerializableMixin might add a to_json() method. Keep mixins focused on a single concern to avoid the diamond problem.",
    "The __new__ method controls object creation before __init__ runs. It is a static method that receives the class as its first argument. Singletons override __new__ to return the same instance every time.",

    # decorators
    "Python decorators wrap functions to add behavior. The @property decorator converts a method into a getter. Use functools.wraps to preserve the original function's metadata.",
    "Decorator factories are functions that return decorators. This lets you pass arguments like @retry(max_attempts=3). The outer function captures parameters, the middle takes the function, and the inner calls it.",
    "Class-based decorators implement __call__ to act as function wrappers. Store state between calls using instance attributes. This is useful for counting invocations or caching results.",
    "The @functools.lru_cache decorator memoizes function results based on arguments. Set maxsize=None for an unbounded cache. Use cache_info() to check hit and miss statistics.",
    "Stacking decorators applies them bottom-up. Writing @A then @B then def f means A(B(f)). Order matters when decorators depend on each other's transformations.",
    "The @contextmanager decorator from contextlib turns a generator into a context manager. Yield separates setup from teardown code. Wrap the yield in try/finally to guarantee cleanup runs.",
    "Decorators can modify function signatures by adding or removing parameters. The wrapt library provides transparent proxies that preserve introspection. Avoid this pattern unless you have a clear use case.",
    "The @singledispatch decorator enables function overloading by argument type. Register additional types with @func.register(int). This provides a clean alternative to chains of isinstance checks.",

    # async
    "Python's asyncio event loop runs coroutines concurrently on a single thread. Use async def to define coroutines and await to suspend until a result is ready. Call asyncio.run() to start the loop.",
    "asyncio.gather() runs multiple coroutines concurrently and returns all results. Pass return_exceptions=True to capture failures without canceling siblings. Results come back in the same order as inputs.",
    "Async context managers use __aenter__ and __aexit__ for resource management. Database connections and HTTP sessions commonly implement this pattern. Use async with to invoke them.",
    "Async generators yield values one at a time inside an async function. Iterate with async for to consume them without blocking. They are perfect for streaming data from a network socket.",
    "asyncio.Queue provides thread-safe producer-consumer communication between coroutines. Put items with await queue.put(item) and consume with await queue.get(). Set maxsize to apply backpressure.",
    "Semaphores in asyncio limit the number of concurrent coroutines. Use asyncio.Semaphore(10) to allow at most 10 parallel requests. This prevents overwhelming an external API with too many connections.",
    "The aiohttp library provides async HTTP client and server. Session objects reuse connections for better performance. Always close the session or use it as an async context manager.",
    "Trio is an alternative async framework that enforces structured concurrency. Every task belongs to a nursery that waits for all children. This eliminates orphaned tasks and makes error handling predictable.",

    # packaging
    "Python packages use pyproject.toml as the standard build configuration. Specify build-system, project metadata, and tool settings in a single file. This replaces the legacy setup.py approach.",
    "Virtual environments isolate project dependencies from the system Python. Use python -m venv .venv to create one. Activate it with source .venv/bin/activate before installing packages.",
    "The pip install -e . command installs a package in editable mode for development. Changes to source files take effect immediately without reinstalling. This requires a valid pyproject.toml.",
    "Wheels are pre-built Python packages that install without compilation. They use the .whl extension and follow PEP 427. Building wheels with python -m build creates both sdist and wheel distributions.",
    "Dependency pinning with pip freeze > requirements.txt locks exact versions. Use pip-compile from pip-tools for better dependency resolution. Pin indirect dependencies to prevent unexpected upgrades.",
    "Namespace packages let multiple distributions contribute to the same import path. Use implicit namespace packages (no __init__.py) or pkgutil-style for compatibility. This enables plugin architectures.",
    "Entry points in pyproject.toml define console scripts and plugins. The [project.scripts] section maps command names to Python callables. After installation, these are available as shell commands.",
    "Conda manages both Python packages and native C libraries. Create environments with conda create -n myenv python=3.11. Conda-forge is the community channel with the most packages.",

    # typing
    "Type hints in Python are optional annotations that help tools catch bugs. Use int, str, list[int], and dict[str, Any] for basic types. Run mypy to check types statically without executing code.",
    "Generic types let you parameterize classes and functions. Define TypeVar T = TypeVar('T') then use it in def first(items: list[T]) -> T. This tells mypy the return type matches the input element type.",
    "The typing.Protocol class defines structural subtyping (duck typing with type safety). Any class that implements the protocol's methods is compatible, no inheritance required.",
    "Union types are written as X | Y in Python 3.10+. Older code uses Union[X, Y] from typing. Optional[X] is shorthand for X | None and indicates a value might be missing.",
    "TypedDict defines the structure of dictionaries with specific keys and value types. Use total=False to mark all keys as optional. This is useful for JSON-like data where keys are known at type-check time.",
    "Literal types restrict values to specific constants. Literal['red', 'green', 'blue'] means only those three strings are valid. Mypy catches any other value assigned to that annotation.",
    "The typing.overload decorator declares multiple function signatures for the same function. The actual implementation has no decorator and handles all cases. This helps mypy narrow return types by input.",
    "ParamSpec captures the parameter signature of a callable for use in decorators. Combined with Concatenate, it lets you type decorators that add or remove parameters precisely.",

    # testing
    "Pytest discovers test functions by name convention: files starting with test_ and functions starting with test_. Run pytest -v for verbose output showing each test result individually.",
    "Fixtures in pytest provide reusable test setup and teardown. Decorate a function with @pytest.fixture and accept it as a parameter in tests. Use scope='module' to share expensive setup across tests.",
    "Parametrize tests with @pytest.mark.parametrize to run the same test with different inputs. Supply a list of tuples for multiple arguments. This reduces duplication and covers more edge cases.",
    "Mocking replaces real objects with fakes during testing. Use unittest.mock.patch to temporarily swap a module-level function. Assert on mock.called and mock.call_args to verify interactions.",
    "Coverage.py measures which lines of code your tests execute. Run pytest --cov=mypackage to generate a coverage report. Aim for 80% coverage but focus on testing critical paths first.",
    "Hypothesis generates random test inputs based on strategies you define. Use @given(st.integers(), st.text()) to fuzz your functions. Hypothesis shrinks failing inputs to the smallest reproducible case.",
    "The pytest-asyncio plugin lets you test async coroutines with pytest. Mark async test functions with @pytest.mark.asyncio. Use the event_loop fixture to control the loop lifecycle.",
    "Test isolation means each test should pass or fail independently. Avoid shared mutable state between tests. Use fresh fixtures and database transactions that roll back after each test.",

    # web_frameworks
    "FastAPI builds on Starlette and Pydantic for type-safe async web APIs. Define endpoints with @app.get('/items/{id}') and add type hints for automatic validation and OpenAPI docs.",
    "Django's ORM maps Python classes to database tables. Define models with fields like CharField and ForeignKey. Migrations track schema changes and apply them with python manage.py migrate.",
    "Flask uses decorators to route URLs to view functions. The @app.route('/hello') decorator binds a path. Flask is minimal by design and relies on extensions for databases, auth, and forms.",
    "ASGI servers like Uvicorn handle async Python web applications. Run with uvicorn app:app --reload for development. ASGI supports WebSockets and long-lived connections that WSGI cannot handle.",
    "Middleware in web frameworks processes requests and responses globally. Use it for logging, CORS headers, authentication, and rate limiting. Middleware runs in order, wrapping the next layer.",
    "WebSocket support in FastAPI uses the @app.websocket('/ws') decorator. Accept the connection with await websocket.accept(). Send and receive messages in a loop for real-time bidirectional communication.",
    "Django REST Framework adds serializers, viewsets, and routers for building APIs on top of Django. Serializers validate incoming data and convert querysets to JSON. Pagination and filtering are built in.",
    "Jinja2 is the default template engine for Flask. It supports template inheritance, macros, and filters. Use {{ variable }} for interpolation and {% block %} for overridable sections.",

    # data_structures
    "Python's collections.defaultdict automatically initializes missing keys with a factory function. Use defaultdict(list) to group items by key without checking existence. This simplifies aggregation code.",
    "Heapq implements a min-heap using a regular list. Push with heapq.heappush and pop the smallest with heapq.heappop. For max-heap behavior, negate the values before pushing.",
    "OrderedDict remembers insertion order and supports move_to_end(). Since Python 3.7, regular dicts also maintain order, but OrderedDict still provides reordering operations and equality that considers order.",
    "Named tuples create lightweight immutable objects with named fields. Use collections.namedtuple or typing.NamedTuple for type hints. They consume less memory than regular classes.",
    "Deque from collections provides O(1) appends and pops from both ends. Use it for implementing queues, sliding windows, and breadth-first search. Set maxlen for a fixed-size circular buffer.",
    "Python sets use hash tables for O(1) average membership testing. Use frozenset for an immutable version that can serve as a dictionary key. Set operations like union, intersection, and difference are built in.",
    "The bisect module maintains sorted lists efficiently. bisect.insort adds elements in sorted order. bisect_left and bisect_right find insertion points for binary search patterns.",
    "ChainMap from collections groups multiple dictionaries into a single view. Lookups search each map in order. This is useful for layered configuration where defaults can be overridden.",

    # additional variety for classes/decorators/async/etc
    "Enum classes in Python define named constants. Use class Color(Enum): RED = 1 to prevent magic numbers. The auto() function assigns values automatically.",
    "The __repr__ method should return a string that could recreate the object. The __str__ method returns a human-readable representation. Always define __repr__ for debugging; __str__ is optional.",
    "Context managers implement __enter__ and __exit__ to manage resources. The with statement guarantees cleanup even if exceptions occur. Use contextlib.closing for objects with a close() method.",
    "Python's itertools module provides memory-efficient iteration tools. chain() flattens nested iterables, product() generates Cartesian products, and groupby() clusters consecutive equal elements.",
    "Generator expressions use parentheses instead of brackets for lazy evaluation. sum(x*x for x in range(1000)) computes without building a list. This saves memory for large sequences.",
    "The walrus operator := assigns and returns a value in a single expression. Use it in while loops and comprehensions to avoid redundant calls. Introduced in Python 3.8.",
    "String formatting with f-strings is the fastest and most readable approach. Use {value:.2f} for decimal formatting and {value!r} for repr. F-strings support arbitrary expressions inside braces.",
    "Python's pathlib provides object-oriented filesystem paths. Use Path('/tmp') / 'file.txt' for concatenation. Methods like .read_text(), .exists(), and .glob() replace os.path functions.",
    "The struct module packs Python values into bytes for binary protocols. Use struct.pack('>I', 42) for big-endian unsigned int. Unpack with struct.unpack to reverse the process.",
    "Multiprocessing in Python bypasses the GIL for CPU-bound tasks. Use Pool.map to distribute work across cores. Shared state requires multiprocessing.Value or Manager objects.",
    "Python descriptors are objects that define __get__, __set__, or __delete__. They power properties, class methods, and static methods. Place them as class attributes to intercept access.",
    "The dis module disassembles Python bytecode for performance analysis. Call dis.dis(func) to see the instructions. This helps understand why certain patterns are faster than others.",
    "sys.getsizeof returns the memory footprint of an object in bytes. Note it does not account for referenced objects. Use pympler or objgraph for deep memory profiling.",
    "The weakref module creates references that do not prevent garbage collection. Use weakref.ref(obj) to observe an object without extending its lifetime. WeakValueDictionary is useful for caches.",
    "Coroutine-based state machines model complex workflows cleanly. Each state is a coroutine that yields the next state. This avoids deeply nested if/elif chains in event-driven code.",
    "Closures capture variables from enclosing scopes. The inner function retains access even after the outer function returns. Use nonlocal to modify a captured variable from within the closure.",
    "The __init_subclass__ hook runs when a class is subclassed. This avoids metaclass complexity for simple registration patterns. Pass keyword arguments in the class definition to configure behavior.",
    "Python's re module compiles regular expressions for pattern matching. Use re.compile for repeated use. Named groups with (?P<name>...) make matches self-documenting.",
    "Logging in Python uses a hierarchy of loggers, handlers, and formatters. Configure with logging.basicConfig for simple cases. Use dictConfig for production setups with file rotation and structured output.",
    "The inspect module reveals function signatures, source code, and call stacks at runtime. Use inspect.signature(func) for parameter introspection. This powers documentation generators and debugging tools.",
    "List comprehensions are more readable and faster than equivalent for loops for building lists. Use conditional expressions for filtering: [x for x in items if x > 0]. Avoid nesting more than two levels.",
    "The operator module provides function versions of built-in operators. operator.itemgetter('name') creates a callable that extracts the 'name' key. This is cleaner than lambdas in sort keys and maps.",
    "Python's pickle module serializes objects to bytes. Never unpickle untrusted data as it can execute arbitrary code. Use JSON or MessagePack for data exchange with external systems.",
    "The functools.reduce function applies a binary function cumulatively. reduce(operator.add, [1,2,3,4]) computes ((1+2)+3)+4. Prefer explicit loops or sum() when readability matters more.",
    "Async iterators implement __aiter__ and __anext__ for asynchronous iteration. Libraries like aiofiles use them for non-blocking file reads. Combine with async for to consume the stream.",
    "Type narrowing in Python uses isinstance checks or assert statements. After if isinstance(x, str), mypy knows x is a str. TypeGuard functions provide custom narrowing logic.",
    "The dataclasses.field function configures individual fields. Use default_factory for mutable defaults like lists. Set repr=False to exclude sensitive fields from the string representation.",
    "Python's abc.ABCMeta can register virtual subclasses that pass isinstance checks without actual inheritance. Call MyABC.register(SomeClass) to register. This supports structural compatibility.",
    "The __getattr__ method is called when normal attribute lookup fails. Use it for lazy initialization or delegation to wrapped objects. __getattribute__ intercepts every access, including existing attributes.",
    "asyncio.TaskGroup (Python 3.11+) provides structured concurrency. All tasks in the group must complete or the entire group is canceled on error. This replaces manual gather-with-exceptions patterns.",
    "The tomllib module (Python 3.11+) reads TOML files natively. Use tomllib.load(f) with a binary file handle. TOML is the standard format for Python project configuration.",
    "Match statements in Python 3.10+ provide structural pattern matching. Use case patterns to destructure objects, sequences, and mappings. Guard clauses add conditions with if after the pattern.",
    "Memory views provide zero-copy slicing of buffer objects like bytes and arrays. Use memoryview(data)[10:20] to access a slice without copying. This is critical for high-performance binary processing.",
    "The __class_getitem__ method enables subscript syntax on classes like MyClass[int]. This is how generic types work. Implement it to create custom generic containers.",
    "Python's threading module provides Thread, Lock, and Event primitives. The GIL limits true parallelism for CPU work, but threading helps with I/O-bound tasks. Use concurrent.futures for higher-level APIs.",
    "Slots on dataclasses (Python 3.10+) use @dataclass(slots=True). This generates __slots__ automatically and improves memory usage. Slotted dataclasses cannot have default class-level mutable attributes.",
    "The importlib module provides programmatic control over imports. Use importlib.import_module('pkg.mod') for dynamic imports. Reload modules with importlib.reload() during development.",
    "Exception groups (Python 3.11+) bundle multiple exceptions together. Raise with ExceptionGroup('errors', [e1, e2]). Catch with except* ValueError to handle specific types within the group.",
    "Buffer protocol objects in Python expose raw memory for efficient data exchange. Numpy arrays, bytes, and bytearray implement it. The memoryview wrapper provides a Python-level interface.",
    "The __prepare__ classmethod on metaclasses controls the namespace used during class body execution. Return an OrderedDict to track definition order, or a custom mapping to intercept attribute assignment.",
    "Python's cProfile module identifies performance bottlenecks. Run with python -m cProfile -s cumulative script.py. Use snakeviz to visualize the profile output as an interactive flame graph.",
    "The collections.Counter class tallies hashable objects. Use Counter(words).most_common(10) to find the top 10 frequent words. Counter supports arithmetic: addition merges counts, subtraction removes them.",
    "Sentinel objects replace None when None is a valid value. Create with _MISSING = object() and check with is. This pattern appears in function defaults and configuration systems.",
    "The __format__ method controls how objects respond to format specifications. Implement it to support custom format strings like f'{obj:.2f}'. This integrates with f-strings and str.format().",
    "Async locks in asyncio prevent race conditions between coroutines. Use async with lock: to acquire and release automatically. Unlike threading locks, asyncio locks are not reentrant.",
    "The zipfile module reads and writes ZIP archives. Use ZipFile('archive.zip', 'w') with write() or writestr(). Set compression=ZIP_DEFLATED for smaller files.",
    "Python's selectors module wraps platform-specific I/O multiplexing. DefaultSelector picks the best backend (epoll on Linux, kqueue on macOS). This is the low-level layer under asyncio.",
    "The textwrap module formats text for terminal display. dedent() removes common leading whitespace. fill() wraps text to a specified width. shorten() truncates with an ellipsis.",
    "Protocol buffers integration in Python uses the protobuf library. Define messages in .proto files and compile with protoc. The generated classes provide serialization, deserialization, and field validation.",
    "The array module stores homogeneous numeric data more compactly than lists. Use array.array('d', values) for double-precision floats. It supports the buffer protocol for zero-copy interop.",
    "Async subprocess execution uses asyncio.create_subprocess_exec. Read stdout with await process.stdout.read(). This lets you run external commands without blocking the event loop.",
    "The __del__ method runs during garbage collection but its timing is unpredictable. Prefer context managers or explicit cleanup methods. Ref cycles with __del__ prevent garbage collection in CPython.",
    "Python's secrets module generates cryptographically secure random values. Use secrets.token_hex(32) for API keys and secrets.compare_digest for timing-safe string comparison.",
    "The ast module parses Python source code into abstract syntax trees. Use ast.parse(source) to get the tree and ast.walk to traverse nodes. This powers linters, formatters, and code generation tools.",
    "Namespace packages allow splitting a package across multiple directories. Remove __init__.py to enable implicit namespace packages. pip installs from different distributions merge into one import path.",
    "The dataclasses.asdict function recursively converts a dataclass to a dictionary. Use it for JSON serialization. Customize with a dict_factory parameter to handle special types.",
    "Python's graphlib.TopologicalSorter (3.9+) sorts directed acyclic graphs. Add edges with add(node, *predecessors). Call static_order() for a flat sorted list or iterate for parallel scheduling.",
    "Type aliases simplify complex type annotations. Write Vector = list[float] or use TypeAlias for clarity. Python 3.12 adds the type statement: type Vector = list[float].",
    "The shelve module provides a persistent dictionary backed by dbm. Use shelve.open('data') as a context manager. Keys must be strings, but values can be any picklable object.",
    "Async file I/O with aiofiles wraps blocking file operations in a thread pool. Use async with aiofiles.open('f.txt') as f: and await f.read(). This prevents blocking the asyncio event loop.",
    "Python's operator.attrgetter creates callables for attribute extraction. attrgetter('name.first') handles nested attributes. This is cleaner than lambda x: x.name.first in sort keys.",
    "The types module provides dynamic class and function creation. types.SimpleNamespace creates objects with arbitrary attributes. types.new_class() builds classes programmatically with full metaclass support.",
]

ML_MEMORIES = [
    # training_loops
    "A basic training loop iterates over batches, computes forward pass, calculates loss, runs backpropagation, and updates weights. Zero the gradients before each backward pass to prevent accumulation from previous steps.",
    "Gradient accumulation simulates larger batch sizes on limited GPU memory. Accumulate gradients over N steps before calling optimizer.step(). Divide the loss by N to keep the effective learning rate consistent.",
    "Mixed precision training uses float16 for forward pass and float32 for gradient updates. PyTorch's autocast context manager handles the conversion. GradScaler prevents underflow in float16 gradients.",
    "Learning rate warmup gradually increases the rate from zero to the target over the first few hundred steps. This stabilizes training for transformers. Follow warmup with cosine or linear decay.",
    "Early stopping monitors validation loss and halts training when it stops improving. Track the best score and a patience counter. Restore the best model weights after stopping.",
    "Distributed data parallel training splits each batch across multiple GPUs. Each GPU computes gradients independently and all-reduce synchronizes them. This scales nearly linearly for large models.",
    "Checkpointing saves model state, optimizer state, and training progress at regular intervals. Use torch.save with a dictionary containing all state. Resume training by loading the checkpoint and continuing.",
    "The training loss curve should decrease steadily. A sudden spike usually means the learning rate is too high. Oscillation suggests the batch size is too small for the learning rate.",

    # loss_functions
    "Cross-entropy loss measures the difference between predicted probabilities and true labels. It combines log softmax and negative log likelihood. Use it for multi-class classification tasks.",
    "Mean squared error (MSE) penalizes large errors quadratically. It is the standard loss for regression tasks. Use Huber loss instead if your data contains outliers that should not dominate the gradient.",
    "Binary cross-entropy with logits applies sigmoid internally and is numerically stable. Use BCEWithLogitsLoss instead of manually applying sigmoid then BCELoss. The pos_weight parameter handles class imbalance.",
    "Triplet loss learns embeddings by pulling anchor-positive pairs closer and pushing anchor-negative pairs apart. The margin parameter sets the minimum distance between positive and negative pairs.",
    "Contrastive loss is used in siamese networks to learn similarity. It minimizes distance for positive pairs and enforces a margin for negative pairs. Temperature scaling controls the sharpness of the distribution.",
    "Focal loss down-weights easy examples to focus on hard ones. The gamma parameter controls how much easy examples are suppressed. It was designed for object detection where background dominates foreground.",
    "KL divergence measures how one probability distribution differs from a reference. It is asymmetric and always non-negative. Use it as a regularization term or for distillation between teacher and student models.",
    "Label smoothing replaces hard one-hot targets with soft targets. Instead of 0 and 1, use 0.05 and 0.95. This prevents overconfident predictions and improves generalization on noisy labels.",

    # architectures
    "ResNet introduced skip connections that let gradients flow through identity shortcuts. This enabled training of networks with over 100 layers. Each residual block adds the input to the output of stacked convolutions.",
    "U-Net uses an encoder-decoder structure with skip connections for semantic segmentation. The encoder contracts spatial dimensions while the decoder expands them. Skip connections preserve fine-grained details.",
    "GANs train a generator and discriminator in adversarial competition. The generator creates fake samples and the discriminator tries to distinguish them from real ones. Training is unstable and requires careful balancing.",
    "Variational autoencoders (VAEs) learn a latent distribution using an encoder-decoder structure. The reparameterization trick allows backpropagation through the sampling step. The loss combines reconstruction and KL divergence.",
    "Graph neural networks operate on graph-structured data by passing messages between nodes. Each node aggregates information from its neighbors. GCN, GAT, and GraphSAGE differ in their aggregation strategies.",
    "Mixture of Experts (MoE) routes each input to a subset of specialized sub-networks. A gating network decides which experts handle each token. This increases model capacity without proportionally increasing compute.",
    "Diffusion models learn to reverse a gradual noising process. The forward process adds Gaussian noise over T steps. The reverse process trains a neural network to predict and remove the noise at each step.",
    "Capsule networks use groups of neurons (capsules) to encode entity properties including pose. Dynamic routing iteratively adjusts coupling coefficients between layers. They handle viewpoint changes better than standard CNNs.",

    # transformers
    "The transformer architecture uses self-attention to model relationships between all positions in a sequence. Multi-head attention runs several attention operations in parallel and concatenates the results.",
    "Positional encoding injects sequence order information into transformer inputs. Sinusoidal encodings use fixed frequencies. Rotary position embeddings (RoPE) encode position through rotation matrices applied to query and key vectors.",
    "BERT is a bidirectional transformer pre-trained with masked language modeling. It masks 15% of input tokens and predicts them from context. Fine-tune BERT on downstream tasks by adding a classification head.",
    "GPT models use causal (left-to-right) attention for autoregressive text generation. Each token attends only to previous tokens. The key insight is that large-scale pre-training on text produces general-purpose language capabilities.",
    "Flash attention computes exact attention with reduced memory by tiling the computation. It avoids materializing the full attention matrix. This enables processing much longer sequences without running out of GPU memory.",
    "Key-value caching stores previously computed key and value projections during autoregressive generation. Each new token only computes its own QKV and attends to the cached values. This makes generation O(n) instead of O(n^2).",
    "LoRA (Low-Rank Adaptation) freezes pre-trained weights and adds small trainable rank decomposition matrices. This reduces trainable parameters by orders of magnitude. Merge the LoRA weights back into the base model for inference.",
    "Vision transformers (ViT) split images into fixed-size patches and treat them as tokens. A linear projection maps each patch to an embedding. A classification token aggregates information for the final prediction.",

    # cnns
    "Convolutional layers apply learned filters to local regions of the input. Each filter detects a specific feature pattern. Stacking multiple layers builds a hierarchy from edges to objects.",
    "Pooling layers reduce spatial dimensions by taking the maximum or average over local regions. Max pooling retains the strongest activation. Global average pooling collapses each feature map to a single value.",
    "Batch normalization normalizes activations within each mini-batch. It reduces internal covariate shift and allows higher learning rates. Place it after the convolution and before the activation function.",
    "Depthwise separable convolutions split a standard convolution into depthwise and pointwise steps. This reduces parameters and computation by a factor proportional to the kernel size. MobileNet relies on this technique.",
    "Dilated (atrous) convolutions expand the receptive field without increasing parameters. Set dilation=2 to skip every other input position. This is essential for dense prediction tasks like semantic segmentation.",
    "1x1 convolutions change the number of channels without altering spatial dimensions. They act as learned linear combinations across channels. Network-in-Network and Inception architectures use them extensively.",
    "Transpose convolutions (deconvolutions) upsample feature maps by inserting zeros and applying a learned filter. They are used in decoder networks for segmentation and generation. Checkerboard artifacts can arise from stride misalignment.",
    "Group convolution partitions input channels into groups processed independently. This reduces parameters and computation proportionally. ResNeXt uses 32 groups to improve accuracy without adding FLOPs.",

    # optimization
    "Stochastic gradient descent (SGD) updates weights using the gradient of the loss on a mini-batch. Add momentum to accelerate convergence and smooth oscillations. Nesterov momentum computes gradients at the look-ahead position.",
    "Adam combines adaptive learning rates with momentum. It maintains running averages of gradients and squared gradients. Bias correction in the first few steps prevents the estimates from being too small.",
    "AdamW decouples weight decay from the gradient update. Standard Adam applies weight decay through the gradient, which interacts poorly with adaptive rates. AdamW applies it directly to the weights.",
    "Learning rate schedulers reduce the rate during training. Cosine annealing smoothly decreases from the initial rate to near zero. Step decay halves the rate at fixed intervals. OneCycleLR provides a schedule with warmup and cooldown.",
    "Gradient clipping prevents exploding gradients by capping the norm. Use torch.nn.utils.clip_grad_norm_ with a max norm of 1.0. This is essential for training recurrent networks and transformers.",
    "The learning rate is the most important hyperparameter. Too high causes divergence, too low wastes compute. Use a learning rate finder that gradually increases the rate and plots the loss curve.",
    "Sharpness-aware minimization (SAM) seeks flat minima that generalize better. It performs two forward-backward passes per step: one to find the worst perturbation and one to minimize loss at that point.",
    "Exponential moving average (EMA) of model weights produces smoother, better-performing models. Maintain a shadow copy of weights updated as theta_ema = alpha * theta_ema + (1-alpha) * theta. Use EMA weights for evaluation.",

    # regularization
    "Dropout randomly sets a fraction of activations to zero during training. This prevents co-adaptation of neurons. At inference time, scale weights by the keep probability or use inverted dropout during training.",
    "Weight decay adds a penalty proportional to the squared norm of the weights. This shrinks weights toward zero and acts as L2 regularization. Typical values are 1e-4 to 1e-2 depending on the model size.",
    "Data augmentation artificially expands the training set. For images, apply random crops, flips, color jitter, and rotations. For text, use synonym replacement, back-translation, and random insertion.",
    "Batch normalization acts as a regularizer because each sample's normalization depends on the mini-batch. This adds noise during training that reduces overfitting. It partially replaces the need for dropout.",
    "Spectral normalization constrains the Lipschitz constant of each layer to one. Divide the weight matrix by its largest singular value. This stabilizes GAN training by controlling the discriminator's gradient.",
    "Mixup creates virtual training examples by linearly interpolating pairs of inputs and labels. Sample lambda from a Beta distribution. CutMix replaces a random patch of one image with another instead of blending globally.",
    "Stochastic depth randomly drops entire residual blocks during training. Each block has a survival probability that decreases with depth. This speeds up training and acts as regularization for very deep networks.",
    "Knowledge distillation trains a smaller student model to match a larger teacher's output distribution. The soft targets from the teacher contain more information than hard labels. Temperature scaling controls softness.",

    # evaluation
    "Precision measures what fraction of positive predictions are correct. Recall measures what fraction of actual positives are found. F1 score is the harmonic mean of precision and recall.",
    "ROC curves plot true positive rate against false positive rate at varying thresholds. AUC (area under the curve) summarizes classification performance in a single number. Random performance gives AUC 0.5.",
    "Confusion matrices show predictions versus true labels for each class. The diagonal represents correct predictions. Off-diagonal elements reveal which classes the model confuses most often.",
    "BLEU score evaluates generated text by comparing n-gram overlap with reference translations. It uses precision with a brevity penalty. BLEU correlates with human judgment at the corpus level but not per-sentence.",
    "Perplexity measures how well a language model predicts a held-out text. It equals the exponential of the average cross-entropy. Lower perplexity means the model assigns higher probability to the test data.",
    "Mean average precision (mAP) is the standard metric for object detection. It computes average precision at different IoU thresholds. COCO mAP averages across IoU thresholds from 0.5 to 0.95.",
    "K-fold cross-validation splits data into K parts, trains K models, and averages results. This gives a more reliable estimate of model performance than a single train-test split. Use stratified splits for imbalanced data.",
    "Calibration measures whether predicted probabilities match actual frequencies. A model predicting 80% confidence should be correct 80% of the time. Use reliability diagrams and expected calibration error to assess this.",

    # additional variety
    "Transfer learning fine-tunes a model pre-trained on a large dataset for a specific downstream task. Freeze early layers that capture general features and train only the later layers. This works even with small datasets.",
    "Embeddings map discrete tokens to continuous vector spaces. Word2Vec and GloVe learn word embeddings from co-occurrence statistics. Contextual embeddings from transformers capture word meaning that varies by context.",
    "Attention mechanisms let models focus on relevant parts of the input. Scaled dot-product attention computes compatibility scores between queries and keys, then uses them to weight values.",
    "Hyperparameter tuning searches for the best model configuration. Grid search is exhaustive but expensive. Bayesian optimization like Optuna builds a surrogate model to focus on promising regions of the search space.",
    "Batch size affects training dynamics beyond just speed. Larger batches give more stable gradients but may converge to sharper minima. Linear scaling rule: increase learning rate proportionally when increasing batch size.",
    "Gradient checkpointing trades compute for memory by recomputing activations during the backward pass instead of storing them. This enables training deeper models on limited GPU memory at the cost of ~30% more compute.",
    "Feature normalization ensures all input features have similar scales. Standardization subtracts the mean and divides by standard deviation. Min-max scaling maps values to [0, 1]. Apply the same transform to test data.",
    "Curriculum learning presents training examples in order of increasing difficulty. Start with simple examples and gradually introduce harder ones. This can speed up convergence and improve final performance.",
    "The bias-variance tradeoff balances underfitting and overfitting. High bias means the model is too simple. High variance means the model memorizes training data. Regularization and more data reduce variance.",
    "Activation functions introduce non-linearity into neural networks. ReLU is the default choice for hidden layers. GELU is smoother and used in transformers. Swish (SiLU) often outperforms ReLU in deeper networks.",
    "Weight initialization affects training stability. Xavier initialization scales weights by the inverse of layer width. Kaiming initialization accounts for ReLU by scaling differently. Poor initialization causes vanishing or exploding gradients.",
    "Residual connections add the input of a block to its output. This creates a gradient highway that prevents vanishing gradients in deep networks. Pre-norm variants apply normalization before the sublayer.",
    "Layer normalization normalizes across feature dimensions for each sample independently. Unlike batch norm, it does not depend on the batch. It is the standard normalization for transformer architectures.",
    "Sequence-to-sequence models map variable-length inputs to variable-length outputs. The encoder produces a context representation and the decoder generates the output autoregressively. Attention connects them.",
    "Reinforcement learning from human feedback (RLHF) aligns language models with human preferences. Train a reward model on human comparisons, then optimize the language model using PPO against that reward.",
    "Quantization reduces model precision from float32 to int8 or int4. Post-training quantization is simple but loses some accuracy. Quantization-aware training simulates low precision during training for better results.",
    "Pruning removes unimportant weights or neurons to reduce model size. Magnitude pruning removes the smallest weights. Structured pruning removes entire channels or attention heads for actual speedup.",
    "Contrastive learning trains representations by pulling similar pairs together and pushing dissimilar pairs apart. SimCLR uses augmented views of the same image as positive pairs. No labels are needed.",
    "The softmax function converts logits to a probability distribution. It exponentiates each value and normalizes by the sum. Temperature scaling divides logits by T before softmax; lower T sharpens the distribution.",
    "Gradient descent finds local minima by iteratively stepping in the direction of steepest descent. The step size is the learning rate. Stochastic variants use random subsets of data for each step.",
    "Neural architecture search (NAS) automates model design. Search strategies include reinforcement learning, evolutionary algorithms, and differentiable approaches. DARTS makes the search space continuous for gradient-based optimization.",
    "Self-supervised learning creates training signal from the data itself. Masked language modeling, contrastive learning, and next-token prediction are examples. This enables pre-training on vast unlabeled datasets.",
    "Model ensembles combine predictions from multiple models for better accuracy. Averaging, voting, and stacking are common strategies. Ensembles reduce variance and can improve calibration.",
    "Tokenization converts raw text into integer sequences for language models. BPE (byte pair encoding) iteratively merges frequent character pairs. SentencePiece handles any language without requiring pre-tokenization.",
    "Attention masking prevents the model from attending to padding tokens or future positions. Causal masks enforce left-to-right attention in decoders. Padding masks ensure variable-length sequences do not interfere.",
    "Gradient accumulation with mixed precision combines two memory-saving techniques. Use autocast for float16 forward pass, accumulate gradients for N steps, then step the optimizer with GradScaler.",
    "The information bottleneck principle says good representations compress input while preserving relevant information about the target. This theoretical framework explains why deep networks generalize despite overparameterization.",
    "Class imbalance in training data skews the model toward the majority class. Address it with oversampling the minority, class weights in the loss, or synthetic data generation with SMOTE.",
    "Distillation compresses a large teacher model into a small student. Match the teacher's softmax output (soft labels) rather than hard targets. The temperature parameter controls how much information soft labels carry.",
    "Optimizer state (momentum, adaptive rates) consumes significant GPU memory. For Adam, each parameter has two extra state tensors. Memory-efficient optimizers like Adafactor and 8-bit Adam reduce this overhead.",
    "Gradient noise injection adds Gaussian noise to gradients during training. The noise variance can be annealed over training. This helps escape sharp minima and has theoretical connections to Bayesian learning.",
    "Test-time augmentation applies data augmentations at inference and averages the predictions. Flip the image, rotate it, and average the outputs. This improves accuracy by 1-2% with minimal extra compute.",
    "Masked autoencoders (MAE) randomly mask large portions of an image and train the model to reconstruct them. Masking 75% of patches forces the model to learn strong visual representations for the visible ones.",
    "Multi-task learning trains a single model on multiple related tasks simultaneously. Shared layers learn general features while task-specific heads specialize. This acts as a regularizer and improves data efficiency.",
    "Differential privacy adds calibrated noise during training to provide mathematical guarantees about individual data points. DP-SGD clips per-sample gradients and adds Gaussian noise. The privacy budget epsilon tracks accumulated exposure.",
    "Federated learning trains models across distributed devices without centralizing data. Each client computes local gradients, and the server aggregates them. FedAvg averages model weights across clients each round.",
    "The lottery ticket hypothesis states that dense networks contain sparse subnetworks that can train to full accuracy. Iterative magnitude pruning finds these winning tickets. This has implications for efficient training.",
    "Continual learning addresses catastrophic forgetting when training on sequential tasks. Elastic weight consolidation (EWC) penalizes changes to weights important for previous tasks. Replay buffers store and revisit old examples.",
    "Zero-shot learning classifies examples from classes not seen during training. CLIP learns joint image-text embeddings that enable zero-shot image classification by comparing image embeddings with text descriptions of classes.",
    "Neural scaling laws describe how model performance improves with scale. Loss decreases as a power law with compute, data, and parameters. These laws help predict performance before investing in expensive training runs.",
    "Sparse attention reduces the quadratic cost of self-attention by restricting which positions attend to each other. Patterns include local windows, dilated, and random. Longformer and BigBird use combinations of these.",
]

SYSADMIN_MEMORIES = [
    "TCP establishes connections with a three-way handshake: SYN, SYN-ACK, ACK. Each packet includes sequence numbers for reliability. The connection state is tracked by both client and server kernel.",
    "Systemd manages Linux services using unit files in /etc/systemd/system/. Use systemctl start, stop, enable, and disable to control services. The journalctl command reads structured logs from systemd's journal.",
    "UFW (Uncomplicated Firewall) provides a simple interface to iptables. Allow specific ports with ufw allow 22/tcp. Default policies should deny incoming and allow outgoing traffic.",
    "Docker containers share the host kernel but have isolated namespaces for processes, network, and filesystems. Images are built from Dockerfiles using layered union filesystems. Each instruction creates a new layer.",
    "Prometheus collects metrics by scraping HTTP endpoints at regular intervals. It stores time-series data and supports PromQL for queries. Alertmanager handles alert routing, grouping, and silencing.",
    "SSH key authentication is more secure than passwords. Generate a key pair with ssh-keygen -t ed25519. Copy the public key to the server with ssh-copy-id. Disable password auth in sshd_config.",
    "DNS resolves domain names to IP addresses through a hierarchical system. Recursive resolvers query root, TLD, and authoritative servers. Cache TTL values control how long records are stored locally.",
    "Nginx load balancing distributes requests across backend servers. Use the upstream directive to define server pools. Strategies include round-robin, least connections, and IP hash for session affinity.",
    "Linux file permissions use owner, group, and other categories. Each has read, write, and execute bits. The chmod command sets permissions numerically (755) or symbolically (u+x). Use chown to change ownership.",
    "Cron jobs schedule recurring tasks. Edit with crontab -e. The five-field format is minute, hour, day-of-month, month, day-of-week. Use systemd timers for more complex scheduling with dependencies.",
    "RAID arrays combine disks for redundancy or performance. RAID 1 mirrors two disks. RAID 5 stripes data with parity across three or more disks. RAID 6 tolerates two simultaneous disk failures.",
    "LVM (Logical Volume Manager) abstracts physical disks into flexible logical volumes. Extend volumes online without unmounting. Snapshots create point-in-time copies for backups without downtime.",
    "Network namespaces isolate network stacks in Linux. Each namespace has its own interfaces, routes, and firewall rules. Docker uses namespaces to give each container its own network stack.",
    "Systemd socket activation starts services on demand when a connection arrives. Define a socket unit that listens on a port. The service starts only when traffic appears, saving resources for rarely used services.",
    "IPtables chains process packets in order: INPUT for incoming, OUTPUT for outgoing, FORWARD for routed. Rules match criteria like source IP, port, and protocol. The first matching rule applies.",
    "Docker Compose defines multi-container applications in a YAML file. Specify services, networks, and volumes declaratively. Run docker compose up to start the entire stack with proper dependency ordering.",
    "Grafana creates dashboards from Prometheus, InfluxDB, and other data sources. Panels display time-series graphs, gauges, and tables. Alerting rules trigger notifications when metrics breach thresholds.",
    "SSH tunneling forwards ports securely through an encrypted connection. Local forwarding with -L maps a remote port to localhost. Remote forwarding with -R exposes a local port on the remote server.",
    "BIND is the reference DNS server implementation. Zone files define records for a domain. SOA, NS, A, AAAA, MX, and CNAME are the most common record types. DNSSEC adds cryptographic signatures.",
    "HAProxy provides advanced load balancing with health checks. Configure frontends to accept connections and backends to route them. ACLs enable content-based routing using headers, paths, or cookies.",
    "Ansible automates server configuration using YAML playbooks. Modules perform tasks like installing packages, copying files, and managing services. Inventory files define target hosts and groups.",
    "Kubernetes orchestrates containerized applications across a cluster. Pods are the smallest deployable unit. Deployments manage replica sets and rolling updates. Services provide stable network endpoints.",
    "ZFS is a combined filesystem and volume manager. It supports checksumming, compression, snapshots, and replication. Send incremental snapshots to a remote server for efficient backup.",
    "Fail2ban monitors log files for failed authentication attempts. It dynamically adds firewall rules to ban offending IPs. Configure jail settings for each service with findtime, maxretry, and bantime.",
    "Rsync efficiently synchronizes files between hosts over SSH. The -a flag preserves permissions and timestamps. Use --delete to remove files on the destination that no longer exist on the source.",
    "Swap space extends virtual memory beyond physical RAM. Create swap with mkswap and swapon. The vm.swappiness kernel parameter controls how aggressively the kernel swaps pages from memory.",
    "Wireguard is a modern VPN protocol that uses public key cryptography. It operates at the kernel level for high performance. Configuration is a simple INI file defining peers with their public keys and allowed IPs.",
    "Let's Encrypt provides free TLS certificates using the ACME protocol. Certbot automates certificate issuance and renewal. Use HTTP-01 or DNS-01 challenges to prove domain ownership.",
    "Journald stores structured logs indexed by service, priority, and time. Query with journalctl -u nginx --since yesterday. Forward logs to a central syslog server or Elasticsearch for aggregation.",
    "NFS (Network File System) shares directories across Linux machines. Export directories in /etc/exports with access controls. Mount on clients with mount -t nfs server:/share /mnt. NFSv4 uses a single port.",
    "Tmux multiplexes terminal sessions. Detach with Ctrl-b d and reattach with tmux attach. Panes and windows organize multiple shells. Tmux sessions survive SSH disconnections.",
    "AppArmor confines programs with per-program security profiles. Profiles specify which files and capabilities a process can access. Use aa-logprof to create profiles from logged access patterns.",
    "BGP (Border Gateway Protocol) routes traffic between autonomous systems on the internet. It uses path vector routing to select the best path. Route advertisements include AS path, next hop, and communities.",
    "Linux control groups (cgroups) limit resource usage for processes. Set memory limits, CPU shares, and I/O bandwidth. Systemd uses cgroups automatically for every service it manages.",
    "Etcd is a distributed key-value store used by Kubernetes for cluster state. It uses the Raft consensus algorithm. Watch keys for changes to trigger configuration updates in real time.",
    "The /proc filesystem exposes kernel and process information as virtual files. /proc/meminfo shows memory stats. /proc/[pid]/status shows per-process details. These files are read-only and computed on demand.",
    "Logrotate manages log file rotation to prevent disk exhaustion. Configure rotation frequency, compression, and retention in /etc/logrotate.d/. The postrotate script can reload the service to pick up the new log file.",
    "MTU (Maximum Transmission Unit) sets the largest packet size for a network interface. Default is 1500 bytes for Ethernet. Jumbo frames use 9000 bytes for higher throughput on local networks. Path MTU discovery avoids fragmentation.",
    "TCP keepalive detects dead connections by sending periodic probes. Configure with net.ipv4.tcp_keepalive_time in sysctl. Applications can also set SO_KEEPALIVE at the socket level.",
    "Docker volumes persist data independently of container lifecycle. Named volumes are managed by Docker. Bind mounts map host directories into the container. Use volumes for databases and other stateful data.",
    "Nginx reverse proxy passes requests to upstream application servers. Use proxy_pass to define the backend. Add headers like X-Real-IP and X-Forwarded-For to preserve client information through the proxy.",
    "Elastic Stack (ELK) collects, stores, and visualizes logs. Filebeat ships log files. Logstash processes and transforms them. Elasticsearch indexes them for fast search. Kibana provides the web interface.",
    "Linux bridge networking connects multiple interfaces into a single broadcast domain. Bridges operate at layer 2. Docker uses bridges to connect containers on the same host. Create with ip link add type bridge.",
    "SSH agent forwarding lets you use local keys on remote servers. Start ssh-agent, add keys with ssh-add, and connect with ssh -A. The remote server requests signatures from your local agent.",
    "Auditd tracks system calls and file access for security compliance. Rules in /etc/audit/rules.d/ specify what to monitor. Use ausearch to query audit logs and aureport for summaries.",
    "NGINX rate limiting controls request rates per client. Use limit_req_zone to define a rate. Apply it with limit_req in a location block. Burst allows short traffic spikes above the rate.",
    "Terraform manages infrastructure as code using declarative configuration. Providers handle cloud APIs. The plan command previews changes. State files track the real infrastructure for drift detection.",
    "Podman runs OCI containers without a daemon. It is compatible with Docker CLI commands. Rootless mode runs containers as a regular user. Pods group related containers with a shared network namespace.",
    "Linux bonding aggregates multiple NICs for redundancy or throughput. Mode 1 (active-backup) provides failover. Mode 4 (802.3ad) uses LACP for load balancing across links.",
    "SELinux enforces mandatory access control at the kernel level. Every process and file has a security context. Policies define which contexts can interact. Use audit2allow to generate policy from denials.",
    "CoreDNS is the default DNS server in Kubernetes. It reads zone data from CoreFile configuration. Plugins handle forwarding, caching, and service discovery. Kubernetes services get automatic DNS names.",
    "Sysctl tunes kernel parameters at runtime. net.core.somaxconn controls the TCP listen queue. vm.overcommit_memory controls memory allocation policy. Persist settings in /etc/sysctl.d/ configuration files.",
    "Docker multi-stage builds reduce image size by separating build and runtime stages. Copy only the compiled artifact from the build stage. The final image contains only the runtime dependencies.",
    "Nmap scans networks for open ports and services. Use -sS for SYN scan, -sV for version detection, and -O for OS fingerprinting. NSE scripts extend scanning with vulnerability checks.",
    "Containerd is the container runtime underneath Docker and Kubernetes. It manages the full container lifecycle: image pull, container creation, execution, and deletion. It speaks the CRI protocol for Kubernetes integration.",
    "Linux VLAN tagging segments a physical network into virtual LANs. Create VLAN interfaces with ip link add link eth0 name eth0.100 type vlan id 100. Trunk ports carry multiple VLANs using 802.1Q tags.",
    "Consul provides service discovery, health checking, and distributed key-value storage. Services register themselves and other services find them through DNS or HTTP API. Connect provides automatic mutual TLS between services.",
    "Inotify watches filesystem events in Linux. Use inotifywait for shell scripts or the Python inotify library. Events include create, modify, delete, and move. This powers log monitoring and configuration reload.",
    "Disk I/O scheduling on Linux controls how read and write requests are ordered. The mq-deadline scheduler is good for databases. Kyber optimizes for fast NVMe devices. Check with cat /sys/block/sda/queue/scheduler.",
    "GlusterFS distributes files across multiple servers for scalable storage. Replicated volumes mirror data for redundancy. Distributed volumes spread data for capacity. Dispersed volumes use erasure coding for efficiency.",
    "Keepalived provides high-availability using VRRP (Virtual Router Redundancy Protocol). A virtual IP floats between servers. When the master fails health checks, the backup takes over the virtual IP within seconds.",
    "SSH certificate authentication scales better than raw key management. A CA signs short-lived user and host certificates. Servers trust the CA, not individual keys. Revocation is simpler with certificate serial numbers.",
    "The Linux OOM killer terminates processes when memory runs out. It scores processes by memory usage, oom_score_adj, and other factors. Set oom_score_adj to -1000 to protect critical services from being killed.",
    "Strace traces system calls made by a process. Run strace -p PID to attach to a running process. Filter with -e trace=network to see only networking calls. This diagnoses permission errors and connection problems.",
    "EXT4 is the default Linux filesystem. It supports journaling, extents, and online resizing. The journal ensures consistency after crashes. Use tune2fs to adjust parameters like reserved block percentage.",
    "Caddy is a web server with automatic HTTPS built in. It obtains and renews certificates from Let's Encrypt without configuration. The Caddyfile format is simpler than Nginx configuration for common use cases.",
    "Linux kernel modules extend functionality without rebooting. Load with modprobe and remove with rmmod. List loaded modules with lsmod. Blacklist unwanted modules in /etc/modprobe.d/ to prevent auto-loading.",
    "TCP BBR congestion control algorithm optimizes throughput on modern networks. It models the network path instead of relying on packet loss. Enable with sysctl net.ipv4.tcp_congestion_control=bbr.",
    "The /etc/fstab file defines filesystem mounts at boot. Each line specifies device, mount point, filesystem type, and options. Use UUID instead of device names for reliability. The nofail option prevents boot failure if a disk is missing.",
    "Rsyslog forwards logs to remote servers over TCP or UDP. Template rules format messages for different destinations. Use TLS for encrypted transport. Rate limiting prevents log floods from overwhelming the server.",
    "Linux io_uring provides high-performance asynchronous I/O. Submit operations to a ring buffer and reap completions without system call overhead per operation. It is faster than epoll for many workloads.",
    "Docker Swarm provides native container orchestration. Initialize with docker swarm init. Deploy services with docker stack deploy. Swarm handles rolling updates, health checks, and service discovery.",
    "The ip command replaces ifconfig for network configuration. Use ip addr show to list addresses, ip route to see routing, and ip link to manage interfaces. Changes are ephemeral unless persisted in network configuration files.",
    "Chrony keeps system time synchronized using NTP. It adjusts the clock smoothly using slewing. Hardware timestamping improves accuracy to microseconds. Check sync status with chronyc tracking.",
    "TLS 1.3 reduces handshake latency to one round trip. It removes insecure cipher suites and mandates perfect forward secrecy. 0-RTT resumption allows instant reconnection for returning clients.",
    "Btrfs is a copy-on-write filesystem with built-in RAID, snapshots, and compression. Subvolumes act as independent filesystem trees. Scrub checks data integrity using checksums stored alongside data.",
    "Ceph provides distributed object, block, and file storage. RADOS distributes data across OSDs using CRUSH mapping. RBD provides block devices for virtual machines. CephFS provides a POSIX filesystem layer.",
]

PHYSICS_MEMORIES = [
    "Newton's second law states F=ma: force equals mass times acceleration. The net force on an object determines how it accelerates. This applies in inertial reference frames where no fictitious forces act.",
    "The first law of thermodynamics says energy is conserved: delta U = Q - W. Internal energy change equals heat added minus work done. This constrains all energy transformations in closed systems.",
    "Coulomb's law gives the electrostatic force between two charges: F = kq1q2/r^2. Like charges repel and opposite charges attract. The force drops off as the square of the distance between them.",
    "The Heisenberg uncertainty principle limits simultaneous knowledge of position and momentum. Delta x times delta p is at least h-bar over two. This is not a measurement limitation but a fundamental property of quantum systems.",
    "Time dilation in special relativity means moving clocks run slower. At velocity v, time dilates by factor gamma = 1/sqrt(1-v^2/c^2). GPS satellites correct for both special and general relativistic time effects.",
    "Snell's law describes refraction: n1 sin(theta1) = n2 sin(theta2). Light bends toward the normal when entering a denser medium. Total internal reflection occurs when the incident angle exceeds the critical angle.",
    "Standing waves form when two waves of equal frequency travel in opposite directions. Nodes are points of zero displacement. The fundamental frequency depends on the length and wave speed of the medium.",
    "Nuclear binding energy holds protons and neutrons together in a nucleus. The strong nuclear force overcomes electrostatic repulsion at short range. Binding energy per nucleon peaks around iron-56, the most stable nucleus.",
    "Conservation of momentum says the total momentum of an isolated system is constant. In elastic collisions, kinetic energy is also conserved. In inelastic collisions, some energy converts to heat or deformation.",
    "Entropy is a measure of disorder in a thermodynamic system. The second law says total entropy never decreases in an isolated system. Statistical mechanics defines entropy as k_B times the log of the number of microstates.",
    "Maxwell's equations unify electricity and magnetism into a single framework. Gauss's law, Faraday's law, Ampere's law, and the no-monopole condition predict electromagnetic waves traveling at the speed of light.",
    "Quantum tunneling allows particles to pass through energy barriers they classically cannot overcome. The probability depends exponentially on barrier width and height. This explains alpha decay and scanning tunneling microscopy.",
    "General relativity describes gravity as spacetime curvature caused by mass and energy. The Einstein field equations relate the stress-energy tensor to the Ricci curvature. Massive objects bend light and stretch time.",
    "Diffraction occurs when waves pass through openings comparable to their wavelength. Single-slit diffraction produces a central maximum with weaker side lobes. Diffraction limits the resolution of optical instruments.",
    "The Doppler effect shifts the frequency of waves due to relative motion between source and observer. Approaching sources appear blue-shifted and receding sources red-shifted. This applies to sound, light, and all waves.",
    "Hooke's law says the restoring force of a spring is proportional to displacement: F = -kx. This applies to any system near a stable equilibrium. Beyond the elastic limit, the material deforms permanently.",
    "The Carnot cycle defines the maximum efficiency of a heat engine operating between two temperatures. Efficiency = 1 - T_cold/T_hot, with temperatures in Kelvin. No real engine can exceed this limit.",
    "Electromagnetic induction produces voltage when magnetic flux through a loop changes. Faraday's law states the induced EMF equals the negative rate of change of flux. This is how generators and transformers work.",
    "The Schrodinger equation governs how quantum states evolve in time. The wave function psi contains all information about the system. Its square magnitude gives the probability density of finding the particle at a position.",
    "Gravitational waves are ripples in spacetime produced by accelerating masses. LIGO detected them from merging black holes in 2015. The waves stretch and compress space perpendicular to their direction of travel.",
    "The photoelectric effect showed light behaves as particles. Photons with energy above the work function eject electrons from a metal surface. Increasing intensity produces more electrons but does not increase their energy.",
    "Simple harmonic motion occurs when the restoring force is proportional to displacement. The period is independent of amplitude. A mass on a spring and a small-angle pendulum both exhibit this behavior.",
    "Blackbody radiation follows the Planck distribution. The peak wavelength shifts according to Wien's displacement law: lambda_max = b/T. The total power radiated scales as T^4 (Stefan-Boltzmann law).",
    "Capacitors store electric charge on parallel plates separated by a dielectric. Capacitance C = epsilon * A/d, proportional to area and inversely proportional to separation. Energy stored is half CV^2.",
    "Angular momentum is conserved in the absence of external torques. An ice skater spins faster when pulling in their arms because moment of inertia decreases. L = I * omega remains constant.",
    "Bernoulli's equation relates pressure, velocity, and height in a flowing fluid. Faster flow means lower pressure. This explains lift on airplane wings, venturi tubes, and the curve of a spinning ball.",
    "The wave-particle duality says quantum objects exhibit both wave and particle properties. Electrons create interference patterns when passed through a double slit. Observation collapses the wave to a particle-like detection.",
    "Thermal conductivity measures how quickly heat flows through a material. Metals have high conductivity due to free electrons. Insulators like styrofoam trap air to reduce conduction.",
    "Electromagnetic waves consist of oscillating electric and magnetic fields perpendicular to each other and to the propagation direction. They travel at 3 x 10^8 m/s in vacuum. The spectrum ranges from radio waves to gamma rays.",
    "The Pauli exclusion principle states that no two fermions can occupy the same quantum state. This explains electron shell structure, the periodic table, and the stability of matter against collapse.",
    "Work is done when a force moves an object through a displacement. W = F dot d = Fd cos(theta). Kinetic energy is half mv^2. The work-energy theorem says net work equals the change in kinetic energy.",
    "Refraction of light through a prism separates white light into its component colors. Each wavelength bends at a different angle because the refractive index varies with wavelength. This is called dispersion.",
    "Electric current is the flow of charge through a conductor. Ohm's law V = IR relates voltage, current, and resistance. Power dissipated in a resistor is P = I^2 R or equivalently P = V^2/R.",
    "The ideal gas law PV = nRT connects pressure, volume, temperature, and amount of gas. It is an approximation that works best at low pressures and high temperatures. Real gases deviate at high pressures.",
    "Quantum entanglement links particles so measuring one instantly determines the state of the other regardless of distance. Bell's theorem shows these correlations cannot be explained by local hidden variables.",
    "Magnetic fields exert forces on moving charges. The Lorentz force is F = qv x B, perpendicular to both velocity and field. Charged particles follow circular or helical paths in uniform magnetic fields.",
    "Interference occurs when two coherent waves overlap. Constructive interference at path difference n*lambda gives bright fringes. Destructive interference at (n+0.5)*lambda gives dark fringes. Young's double slit demonstrates this.",
    "Heat engines convert thermal energy to work. The Otto cycle models gasoline engines with two adiabatic and two isochoric processes. Diesel cycles use isobaric expansion. Efficiency depends on compression ratio.",
    "The speed of sound depends on the medium's density and elasticity. In air at room temperature, it is about 343 m/s. Sound travels faster in water (1480 m/s) and much faster in steel (5960 m/s).",
    "Centripetal acceleration is v^2/r directed toward the center of a circular path. It requires a centripetal force like gravity for orbits or tension for a ball on a string. There is no centrifugal force in an inertial frame.",
    "Superconductors have zero electrical resistance below a critical temperature. They expel magnetic fields (Meissner effect). BCS theory explains conventional superconductivity through Cooper pairs of electrons.",
    "Archimedes' principle says the buoyant force on a submerged object equals the weight of displaced fluid. An object floats when its average density is less than the fluid. This determines the draft of a ship.",
    "The strong nuclear force binds quarks into protons and neutrons. It is mediated by gluons and described by quantum chromodynamics (QCD). The force increases with distance, confining quarks inside hadrons.",
    "Polarization restricts the oscillation direction of light waves. Linear polarizers transmit light oscillating in one plane. Malus's law gives the transmitted intensity through two polarizers as I = I0 cos^2(theta).",
    "Gauss's law says the electric flux through a closed surface equals the enclosed charge divided by epsilon_0. This simplifies calculating fields with spherical, cylindrical, or planar symmetry.",
    "Hubble's law states distant galaxies recede at velocities proportional to their distance: v = H0 * d. This shows the universe is expanding. The Hubble constant H0 is about 70 km/s per megaparsec.",
    "Nuclear fission splits heavy nuclei into lighter fragments, releasing energy. Uranium-235 absorbs a neutron and splits into two smaller nuclei plus additional neutrons. Chain reactions power nuclear reactors and weapons.",
    "The uncertainty principle also applies to energy and time: delta E * delta t >= h-bar/2. Virtual particles can briefly violate energy conservation within the uncertainty window. This underlies quantum vacuum fluctuations.",
    "Gyroscopic precession occurs when a torque is applied to a spinning object. The angular momentum vector traces a cone. The precession rate depends on the torque, angular momentum magnitude, and tilt angle.",
    "Laser light is coherent, monochromatic, and collimated. Stimulated emission produces photons identical in phase, frequency, and direction. Population inversion in the gain medium is required for lasing to occur.",
    "Friction opposes relative motion between surfaces. Static friction prevents motion up to a maximum value mu_s * N. Kinetic friction acts on sliding surfaces at mu_k * N, typically less than the static maximum.",
    "The cosmic microwave background is thermal radiation from 380,000 years after the Big Bang. Its near-perfect blackbody spectrum at 2.725 K and tiny anisotropies encode the seeds of large-scale cosmic structure.",
    "Resonance occurs when a driving force matches the natural frequency of a system. The amplitude increases dramatically. Damping limits the peak amplitude. Resonance explains bridge collapses and radio tuning.",
    "Fluid viscosity measures resistance to flow. Newtonian fluids like water have constant viscosity. Non-Newtonian fluids like ketchup change viscosity under stress. The Reynolds number predicts whether flow is laminar or turbulent.",
    "Inductors store energy in magnetic fields. The inductance L depends on coil geometry. The induced EMF opposes changes in current (Lenz's law). In AC circuits, inductors introduce phase shift between voltage and current.",
    "The Chandrasekhar limit of about 1.4 solar masses is the maximum mass for a stable white dwarf. Beyond this, electron degeneracy pressure cannot support the star. The star collapses to a neutron star or black hole.",
    "Entropy can be interpreted as missing information. The Boltzmann formula S = k_B ln(W) connects thermodynamic entropy to the number of microstates. Information entropy in bits is related by a factor of k_B ln(2).",
    "Bremsstrahlung radiation is emitted when charged particles decelerate. X-ray tubes produce it by accelerating electrons into a metal target. The continuous spectrum has a sharp cutoff at the maximum electron energy.",
    "Relativistic mass increases with velocity, approaching infinity as speed approaches c. This is why no massive object can reach light speed. The energy-mass equivalence E = mc^2 applies to rest mass in modern usage.",
    "The Coriolis effect deflects moving objects on a rotating frame, such as Earth. It causes cyclones to rotate counterclockwise in the northern hemisphere. Long-range artillery and weather systems must account for it.",
    "Compton scattering occurs when a photon bounces off an electron, losing energy. The wavelength shift depends on the scattering angle but not the initial wavelength. This demonstrated the particle nature of X-rays.",
    "Phase transitions occur at specific temperatures and pressures. First-order transitions (melting, boiling) involve latent heat. Second-order transitions (ferromagnetic) have continuous energy but discontinuous heat capacity.",
    "The de Broglie wavelength assigns a wavelength to any particle: lambda = h/p. Electrons with typical lab energies have wavelengths comparable to atomic spacings. This enables electron diffraction and electron microscopy.",
    "Kirchhoff's laws for circuits: the junction rule (currents sum to zero at a node) and the loop rule (voltages sum to zero around any closed path). These follow from charge conservation and energy conservation.",
    "Nuclear fusion combines light nuclei into heavier ones, releasing energy. The proton-proton chain powers the Sun by fusing hydrogen into helium. Achieving fusion on Earth requires temperatures above 100 million kelvin.",
    "The equivalence principle states that gravitational and inertial mass are identical. An observer in an accelerating elevator cannot distinguish acceleration from gravity. This is the foundation of general relativity.",
    "Phonons are quantized vibrations in a crystal lattice. They carry heat in insulators and interact with electrons in metals. The Debye model describes specific heat using a phonon spectrum.",
]

COOKING_MEMORIES = [
    "Sauteing uses high heat and a small amount of fat to cook food quickly. Keep ingredients moving in the pan to prevent burning. The pan should be hot enough that food sizzles immediately when added.",
    "Braising combines dry heat and wet heat. First sear the meat at high temperature to develop a crust, then cook slowly in liquid at low temperature. Collagen converts to gelatin over hours, making tough cuts tender.",
    "Mise en place means preparing all ingredients before cooking starts. Measure, chop, and organize everything. This prevents mistakes and makes the cooking process smooth and enjoyable.",
    "The Maillard reaction occurs between amino acids and sugars above 280F. It creates hundreds of flavor compounds responsible for browned meat, toasted bread, and roasted coffee. It is not the same as caramelization.",
    "Sourdough starters contain wild yeast and lactobacillus bacteria. Feed them equal weights of flour and water daily. The bacteria produce lactic acid that gives sourdough its tangy flavor and long shelf life.",
    "A sharp knife is safer than a dull one because it requires less force and slips less. Hone the edge with a steel before each use. Sharpen on a whetstone when honing no longer restores the edge.",
    "Bechamel is a mother sauce made from butter, flour, and milk. Melt butter, whisk in equal weight of flour to make a roux, then gradually add warm milk. Season with nutmeg, salt, and white pepper.",
    "Vacuum sealing food for sous vide removes air to ensure even heat transfer. Cook in a water bath at precise temperatures. Steak at 130F for 2 hours gives a perfectly medium-rare result edge to edge.",
    "Emulsification combines two immiscible liquids like oil and vinegar. Lecithin in egg yolks stabilizes mayonnaise. Mustard also acts as an emulsifier. Add oil slowly while whisking vigorously.",
    "Caramelization breaks down sugar at temperatures above 320F. Different sugars caramelize at different temperatures. Dry caramel is made by heating sugar directly. Wet caramel dissolves sugar in water first.",
    "Fermented kimchi develops complex flavors over weeks. Salt napa cabbage to draw out moisture, then pack with gochugaru, garlic, ginger, and fish sauce. Ferment at room temperature for 3-5 days before refrigerating.",
    "The claw grip protects fingers while cutting. Curl fingertips inward and rest the knife blade against the knuckles. The blade moves up and down while the guide hand feeds the food.",
    "Deglazing lifts fond (browned bits) from the pan with liquid. Add wine, stock, or vinegar to the hot pan after searing. Scrape the bottom to dissolve the caramelized drippings into a flavorful sauce base.",
    "Blanching briefly boils vegetables then plunges them into ice water. This sets the color, halts enzyme activity, and loosens skins. Blanch green beans for 2 minutes to retain their bright color and snap.",
    "Bread baking requires understanding gluten development. Kneading aligns gluten proteins into an elastic network that traps gas. Autolyse (resting dough after mixing) hydrates flour and reduces kneading time.",
    "Acids like lemon juice and vinegar brighten flavors and balance richness. Add acid at the end of cooking to preserve its brightness. A squeeze of lime can transform a flat dish into something vibrant.",
    "Smoking uses low heat and wood smoke to cook and flavor food. Cold smoking at 90F adds flavor without cooking. Hot smoking at 225-275F cooks the food slowly. Different woods give different flavors.",
    "Tempering chocolate involves carefully controlling temperature to create stable cocoa butter crystals. Heat to 115F, cool to 81F, then warm to 89F. Properly tempered chocolate has a glossy finish and clean snap.",
    "Stock is made by simmering bones, aromatics, and water for hours. Roast the bones first for brown stock. Keep the liquid below a boil to avoid cloudiness. Strain and reduce for more concentrated flavor.",
    "Dry brining salts meat ahead of time to improve seasoning and texture. The salt draws moisture out, dissolves in it, and is reabsorbed. This denatures surface proteins for better browning. Use 1% salt by weight.",
    "Julienne cuts produce thin, uniform matchstick shapes about 2mm wide. First cut the vegetable into thin planks, then stack and cut into strips. Consistent size ensures even cooking.",
    "Roux thickens sauces and soups using equal parts fat and flour. A white roux cooks for 2 minutes. A blond roux cooks longer for nutty flavor. A dark roux for gumbo cooks 30-45 minutes for deep color.",
    "Confit slowly cooks food submerged in fat at low temperatures. Duck legs confit cook at 250F for 3 hours in duck fat. The fat preserves the meat and the slow cooking makes it incredibly tender.",
    "Pickling preserves food in acidic brine. Quick pickles use vinegar heated with sugar, salt, and spices. Fermented pickles use salt brine and naturally occurring lactobacillus. Fermented pickles develop more complex flavors.",
    "Wok cooking requires extremely high heat. The wok hei (breath of the wok) comes from fat vaporizing on the hot metal and briefly igniting. Work in small batches to maintain heat. Toss ingredients constantly.",
    "Pasta water should be salty like the sea. Reserve a cup of starchy cooking water before draining. Add the pasta water to your sauce to help it emulsify and cling to the noodles.",
    "Reduction concentrates flavors by simmering liquid to evaporate water. A demi-glace is stock reduced by half. A gastrique reduces sugar and vinegar for a sweet-sour sauce base. Never reduce salty liquids without tasting.",
    "Miso paste adds deep umami flavor to soups, marinades, and dressings. White miso is mild and sweet. Red miso is stronger and saltier. Never boil miso as high heat destroys its beneficial enzymes.",
    "Chiffonade is a cutting technique for leafy herbs and greens. Stack leaves, roll them tightly, and slice thin ribbons. Use for basil garnish on pasta or mint in salads.",
    "Poaching cooks delicate foods in liquid just below the boiling point, around 160-180F. Gentle bubbles barely break the surface. Poach eggs in water with a splash of vinegar. Poach fish in court bouillon.",
    "Fermented hot sauce develops flavor over weeks. Blend peppers with 3-5% salt by weight, pack in a jar, and let bacteria convert sugars to lactic acid. Strain and blend with vinegar after fermentation.",
    "The five basic tastes are sweet, salty, sour, bitter, and umami. Balancing all five creates complete flavor. Umami from mushrooms, soy sauce, and parmesan adds depth that salt alone cannot provide.",
    "Laminated dough creates flaky layers in croissants and puff pastry. Wrap butter in dough and repeatedly fold and roll. Each fold doubles the layers. Six folds create 729 alternating layers of dough and butter.",
    "Rendering fat melts it slowly from meat trimmings. Start with water in the pot to prevent scorching. Cook on low heat until the fat liquefies and solid bits (cracklings) become crispy. Strain and refrigerate.",
    "Grilling over direct heat sears food at high temperatures for char and crust. Move food to indirect heat to finish cooking through. A two-zone fire gives you control over both methods on one grill.",
    "Compound butter mixes softened butter with herbs, garlic, or citrus zest. Roll in plastic wrap and refrigerate. Slice rounds onto grilled steak, roasted vegetables, or fresh bread for instant flavor.",
    "Toasting whole spices in a dry pan releases essential oils and deepens flavor. Heat until fragrant, about 2 minutes, shaking the pan often. Grind immediately after toasting for the most potent seasoning.",
    "Ceviche cures raw fish in citrus juice. The acid denatures proteins, firming the texture and turning it opaque. Mix with diced onion, chili, and cilantro. Let it cure for 15-30 minutes for the best texture.",
    "Resting meat after cooking lets juices redistribute. Cut immediately and juices pour out. Rest a steak for 5 minutes and a roast for 15-20. The internal temperature rises 5-10 degrees during resting.",
    "Pasta shapes are designed to match specific sauces. Ridged tubes like rigatoni hold chunky meat sauces. Long thin shapes like spaghetti pair with olive oil and light sauces. Small shapes suit soups.",
    "Brine solutions of 3-6% salt by weight improve moisture retention in poultry and pork. Soak chicken in brine for 4-12 hours before roasting. The salt denatures muscle proteins so they hold more water during cooking.",
    "Gelatin sets liquids into wobbly solids. Bloom sheet or powdered gelatin in cold water, then dissolve in warm liquid. Use 2% gelatin by weight for a soft set or 4% for firm. Pineapple enzymes prevent setting.",
    "Butter burns around 350F because of its milk solids. Clarified butter (ghee) removes the solids and can handle 450F. Make ghee by gently simmering butter until the solids brown and sink, then strain.",
    "The smoke point of an oil determines its best use. Extra virgin olive oil smokes at 375F, good for sauteing. Avocado oil handles 520F for searing. Flaxseed oil has a low smoke point and works best raw.",
    "Lacto-fermentation preserves vegetables using salt and natural bacteria. Pack vegetables tightly in a jar, cover with 2-3% salt brine, and keep submerged. Ferment at room temperature for 1-4 weeks.",
    "Tahini is ground sesame paste used in hummus, dressings, and sauces. Mix with lemon juice, garlic, and water for a versatile sauce. It thickens when water is first added, then loosens with more liquid.",
    "Deep frying at 350-375F creates a crispy exterior while cooking the interior. The hot oil instantly vaporizes surface moisture, forming a crust. Fry in small batches to maintain oil temperature.",
    "Blind baking pre-cooks a pie crust before filling. Line the dough with parchment and fill with pie weights or dried beans. Bake at 400F for 15 minutes, remove weights, and bake 5 more minutes.",
    "Umami-rich ingredients intensify savory flavor. Parmesan, mushrooms, soy sauce, fish sauce, tomato paste, and anchovies all pack concentrated glutamate. Combining multiple umami sources creates synergistic depth.",
    "Tempeh is made by fermenting cooked soybeans with Rhizopus mold. The mycelium binds the beans into a firm cake. Marinate and pan-fry until crispy. It has a nutty, earthy flavor and more texture than tofu.",
    "Custard sets when eggs coagulate between 160-180F. Creme brulee bakes in a water bath for gentle even heat. The water prevents the edges from overcooking before the center sets.",
    "Agar-agar is a vegetarian gelatin alternative from seaweed. It sets at room temperature and holds at higher temperatures than gelatin. Use 0.5-1% by weight for a firm gel. Dissolve in boiling liquid.",
    "Flour types differ in protein content. Bread flour at 12-14% develops strong gluten. All-purpose at 10-12% is versatile. Cake flour at 7-9% gives tender crumb. Protein content determines the structure of baked goods.",
    "Smoking meat with fruit woods like apple and cherry gives mild, sweet smoke flavor. Hickory is stronger and pairs with pork and beef. Mesquite burns hot and is best for short cooks or adding smoke at the end.",
    "Roasting vegetables at 425F caramelizes their natural sugars. Cut pieces to uniform size, toss with oil and salt, and spread in a single layer. Crowding the pan causes steaming instead of browning.",
    "Buttermilk marinades tenderize chicken. The lactic acid gently breaks down surface proteins. Marinate for 4-24 hours. This is the secret to tender fried chicken with a craggy, crispy crust.",
    "Choux pastry relies on steam for lift. Cook flour and water on the stove to form a paste, then beat in eggs. Pipe and bake at high heat. The water in the dough turns to steam and puffs the pastry.",
    "Knife cuts affect cooking speed and presentation. Brunoise is 3mm dice. Small dice is 6mm. Medium dice is 12mm. Large dice is 20mm. Consistent cuts ensure even cooking and a professional appearance.",
    "Beurre blanc is an emulsified butter sauce. Reduce white wine and shallots until almost dry. Remove from heat and whisk in cold butter a piece at a time. The lecithin in butter creates a creamy emulsion.",
    "Curing with salt and sugar preserves fish and meat. Gravlax cures salmon with salt, sugar, and dill for 48 hours. The salt draws out moisture while sugar balances flavor. Slice paper thin to serve.",
    "Spherification uses sodium alginate and calcium to create gel spheres. Mix alginate into the flavored liquid and drop into a calcium bath. Reverse spherification dips calcium-rich liquids into an alginate bath.",
    "Broth and stock differ: broth is made with meat, stock with bones. Stock has more gelatin from collagen and sets when chilled. The best stock comes from roasted bones simmered for 12-24 hours.",
    "Resting bread dough in the refrigerator slows fermentation. Cold fermentation develops more complex flavors over 12-72 hours. The dough is also easier to shape when cold. Let it warm slightly before baking.",
    "Dutch ovens retain heat evenly for stews, braises, and bread. The heavy lid traps steam. Preheat the dutch oven for no-knead bread to create a steamy environment that develops a crispy crust.",
]

MUSIC_MEMORIES = [
    "The major scale follows the pattern whole-whole-half-whole-whole-whole-half. Starting from C, this gives C-D-E-F-G-A-B-C. All other major scales follow the same interval pattern starting from a different root note.",
    "Guitar strings are tuned E-A-D-G-B-E from low to high in standard tuning. The interval between most strings is a perfect fourth, except between G and B which is a major third.",
    "A compressor reduces the dynamic range of audio by attenuating signals above a threshold. The ratio controls how much reduction is applied. Attack and release times shape how the compressor responds to transients.",
    "Mixing starts with setting levels. Get a rough balance using faders alone before reaching for EQ or compression. The most important element should be the loudest. Reference your mix against professional tracks.",
    "The pentatonic scale uses five notes instead of seven. The minor pentatonic (1-b3-4-5-b7) is the foundation of blues and rock guitar solos. It sounds good over almost any chord in the key.",
    "Seventh chords add a note a seventh above the root. Major seventh (1-3-5-7) sounds jazzy and warm. Dominant seventh (1-3-5-b7) creates tension that resolves to the tonic. Minor seventh (1-b3-5-b7) is mellow and smooth.",
    "Time signatures indicate beats per measure and note value. 4/4 has four quarter-note beats. 3/4 has three (waltz time). 6/8 has six eighth notes grouped in two sets of three, giving a different feel from 3/4.",
    "Electronic music genres evolved from synthesizer and drum machine experiments. House music uses four-on-the-floor kicks at 120-130 BPM. Techno is harder and minimal. Drum and bass runs at 170+ BPM with syncopated breakbeats.",
    "Intervals are the distance between two notes. A minor third spans three half steps. A perfect fifth spans seven half steps. Intervals are the building blocks of chords and melodies.",
    "Piano pedaling connects notes that fingers cannot hold. The sustain pedal lifts all dampers. Change the pedal with each harmony change to avoid muddiness. Half-pedaling provides subtle sustain control.",
    "EQ (equalization) shapes the frequency content of audio. Cut muddy frequencies around 200-500Hz. Boost presence around 3-5kHz for vocals. High-pass filter everything that does not need low end.",
    "The circle of fifths arranges all twelve keys by ascending perfect fifths. Moving clockwise adds one sharp. Moving counterclockwise adds one flat. Adjacent keys share six of seven notes, making modulation smooth.",
    "Polyrhythm layers two different rhythmic patterns simultaneously. Three against two (3:2) is the most common. West African drumming uses complex polyrhythmic patterns. Hemiola accents groups of two within a triple meter.",
    "MIDI (Musical Instrument Digital Interface) transmits note, velocity, and control data between devices. It does not carry audio. MIDI channels separate instruments. CC messages control parameters like modulation and expression.",
    "Reverb simulates acoustic spaces. Room reverb is short and subtle. Hall reverb is lush and long. Plate reverb has a bright, dense character. Use pre-delay to separate the dry signal from the reverb tail.",
    "The blues scale adds a flat fifth (blue note) to the minor pentatonic. This chromatic passing tone creates the characteristic blues tension. Bend into the blue note for expressive playing.",
    "Chord inversions rearrange which note is on the bottom. Root position has the root on bottom. First inversion has the third. Second inversion has the fifth. Inversions create smoother bass lines between chords.",
    "Sidechain compression ducks one signal when another plays. The classic technique ducks the bass when the kick drum hits. Set the kick as the sidechain input to the bass compressor. This creates rhythmic pumping.",
    "Modes are scales derived from the major scale starting on different degrees. Dorian (2nd degree) is minor with a raised sixth. Mixolydian (5th degree) is major with a lowered seventh. Each mode has a distinct character.",
    "Drum patterns define the groove. A basic rock beat has kick on 1 and 3, snare on 2 and 4, and hi-hat on eighth notes. Shifting the kick creates different feels. Ghost notes on the snare add subtlety.",
    "Parallel compression blends a heavily compressed signal with the original. This retains transient detail while adding sustain and body. Send drums to a bus, crush it with a compressor, and mix it in subtly.",
    "The harmonic series produces overtones at integer multiples of the fundamental frequency. The first overtone is an octave above. The second is a perfect fifth above that. These overtones define the timbre of instruments.",
    "Song structure typically follows verse-chorus-verse-chorus-bridge-chorus. The verse develops the story. The chorus delivers the hook. The bridge provides contrast. Pre-choruses build tension before the chorus arrives.",
    "Synthesizer oscillators generate basic waveforms. Sine waves are pure. Square waves are hollow. Sawtooth waves are bright and rich. Triangle waves sit between sine and square. Combine and filter them for new timbres.",
    "Panning places sounds in the stereo field. Center the kick, bass, snare, and lead vocal. Pan guitars, keyboards, and backing vocals to the sides. Hard panning to extreme left and right creates width.",
    "Relative minor keys share the same notes as their major counterpart. A minor is the relative minor of C major. Start the scale on the sixth degree. Minor keys give a darker, more melancholic sound.",
    "A capo raises the pitch of a guitar by clamping across all strings. Place it at the second fret to play in a higher key using the same chord shapes. Capos let singers change key without learning new chords.",
    "Delay effects repeat a signal after a set time. Tempo-synced delays create rhythmic patterns. Tape delay emulations add warmth through subtle pitch variations. Ping-pong delay alternates between left and right channels.",
    "Counterpoint combines independent melodic lines that sound harmonious together. Bach's fugues are masterpieces of counterpoint. Each voice enters with the subject and develops independently while following harmonic rules.",
    "Microphone polar patterns determine what direction they pick up sound. Cardioid rejects sound from the rear. Omnidirectional picks up equally from all directions. Figure-8 picks up front and back but rejects the sides.",
    "Tritone substitution replaces a dominant seventh chord with one a tritone away. G7 can be replaced with Db7 because they share the same tritone interval (B and F). This creates chromatic bass motion in jazz.",
    "Mastering prepares a final mix for distribution. It involves subtle EQ, compression, limiting, and level matching. The goal is to make the track sound polished and translate across all playback systems.",
    "Barre chords move a basic chord shape up the neck by using the index finger as a capo. An E-shape barre at the third fret is a G major chord. This gives access to all keys with two basic shapes.",
    "Quantization snaps MIDI notes to a rhythmic grid. Full quantize makes timing perfectly mechanical. Partial quantize (50-75%) preserves human feel while tightening the performance.",
    "The Nashville number system uses numbers instead of letter names for chords. A I-IV-V progression works in any key. Musicians read charts instantly without transposing. It is the standard for session players.",
    "Gain staging sets proper signal levels through the entire audio chain. Each plugin and processor should receive signal at optimal levels. Clipping at any stage introduces distortion. Keep peaks around -6dB on individual tracks.",
    "Vibrato adds expressiveness by oscillating pitch slightly above and below the note. Guitar vibrato bends the string back and forth. Classical violin vibrato rolls the fingertip. Too fast sounds nervous; too slow sounds wobbly.",
    "Arpeggios play the notes of a chord one at a time. Sweep picking on guitar moves the pick across strings in one fluid motion. Arpeggios outline harmony and add movement when sustained chords feel static.",
    "The dominant seventh chord wants to resolve to the tonic. V7 to I is the strongest resolution in tonal music. The tritone within the V7 chord resolves by half-step in contrary motion to notes of the I chord.",
    "Layering sounds in production builds richness. Stack multiple synth patches at different octaves. Blend a sub bass with a mid-range bass for fullness. Layer a clap with a snare for impact. Check in mono for phase issues.",
    "Jazz improvisation follows the chord changes. Learn the scales that fit each chord type. Target chord tones on strong beats. Use approach notes, enclosures, and chromatic passing tones to create melodic interest.",
    "Audio buses route multiple tracks through shared processing. Send all drum tracks to a drum bus for group compression. Send vocals through a vocal bus for unified EQ. This simplifies mixing and adds cohesion.",
    "Swing feel pushes the offbeat notes later than straight eighth notes. A 60% swing delays the second note of each pair. Jazz and blues use swing extensively. Quantize with swing percentage for programmed grooves.",
    "Secondary dominants are major or dominant chords built on non-tonic scale degrees. V/V resolves to the V chord. They add chromatic color and temporary key changes. Use them to create stronger chord motion.",
    "Acoustic treatment absorbs and diffuses sound reflections in a room. Bass traps in corners tame low-frequency buildup. Absorption panels at first reflection points reduce comb filtering. Diffusers scatter sound evenly.",
    "The loudness war pushed masters to increasingly higher volumes using limiting. This sacrifices dynamic range and causes listener fatigue. Streaming platforms normalize loudness, making the loudness war unnecessary.",
    "Grace notes are brief notes played just before or after the main note. They add ornamentation without changing the rhythm. Acciaccaturas are crushed against the beat. Appoggiaturas lean on the beat before resolving.",
    "Sampling rate determines the highest frequency digital audio can capture. 44.1kHz covers the full audible range (up to ~20kHz per Nyquist theorem). 96kHz and 192kHz provide headroom for processing but larger file sizes.",
    "Modal interchange borrows chords from parallel keys. Using a bVII chord from the parallel minor in a major key creates an unexpected sound. The Beatles frequently used modal interchange for their distinctive harmony.",
    "Double tracking records a performance twice and pans the takes left and right. The subtle timing and pitch differences create a wide, full sound. ADT (automatic double tracking) simulates this with short delays.",
    "Augmented sixth chords are chromatic chords that resolve outward to the dominant. Italian, French, and German varieties differ by one note. They create intense tension through the augmented sixth interval.",
    "Phase correlation measures the relationship between left and right stereo channels. A reading of +1 means identical (mono). Zero means uncorrelated. Negative values indicate phase problems that cause cancellation in mono.",
    "Call and response is a musical conversation between two phrases. One instrument plays a phrase (call) and another answers (response). Blues, gospel, and West African music use this structure extensively.",
    "The 12-bar blues follows a specific chord progression: four bars of I, two bars of IV, two bars of I, then V-IV-I-I (or V). This form is the foundation of blues, early rock and roll, and jazz blues.",
    "Tape saturation adds harmonics and subtle compression. Running audio through a tape emulation plugin warms the sound. Tape naturally rolls off harsh high frequencies and adds low-end weight.",
    "Tuplets divide beats into non-standard groupings. Triplets divide a beat into three equal parts. Quintuplets divide into five. Tuplets create rhythmic tension against the underlying meter.",
    "LUFS (Loudness Units relative to Full Scale) measures perceived loudness. Streaming services target around -14 LUFS. Measure integrated loudness over the full track. Short-term and momentary readings show dynamic variation.",
    "Reharmonization replaces original chords with new ones that still support the melody. Substitute diatonic chords with jazz voicings. Add extensions (9ths, 11ths, 13ths) for color. This transforms simple songs into sophisticated arrangements.",
    "The proximity effect boosts bass frequencies when a sound source is close to a directional microphone. Singers use it to add warmth. Back away to reduce boominess. Omnidirectional microphones are not affected.",
    "Polymeters layer patterns of different lengths that cycle independently. A 3-beat pattern against a 4-beat pattern aligns every 12 beats. This creates evolving rhythmic complexity used in African drumming and progressive rock.",
    "Mid-side processing separates stereo audio into center (mid) and sides. Boost the sides for wider stereo image. Cut the sides to narrow the sound. EQ the mid independently to clean up the center.",
    "The overtone series of a brass instrument determines its available notes. Players change pitch by adjusting lip tension (embouchure) to select different harmonics. Valves and slides extend the fundamental to fill in the gaps.",
    "Dithering adds low-level noise when reducing bit depth. This prevents quantization distortion in quiet passages. Apply dither only once as the final step when bouncing to 16-bit for distribution.",
]

FINANCE_MEMORIES = [
    "Stock exchanges match buy and sell orders through order books. Limit orders specify a maximum buy or minimum sell price. Market orders execute immediately at the best available price. Bid-ask spread is the cost of immediacy.",
    "Modern portfolio theory diversifies investments to maximize return for a given risk level. The efficient frontier shows optimal portfolios. Adding uncorrelated assets reduces portfolio variance without sacrificing expected return.",
    "Value at Risk (VaR) estimates the maximum loss at a given confidence level over a time period. A 95% daily VaR of $1M means losses should exceed $1M on only 5% of trading days. It does not predict the size of tail losses.",
    "Call options give the right to buy an asset at a strike price before expiration. Their value increases when the underlying price rises. The premium paid is the maximum loss. Potential gain is theoretically unlimited.",
    "Bond prices move inversely to interest rates. When rates rise, existing bond prices fall because new bonds offer higher yields. Duration measures sensitivity to rate changes. Longer duration means more price volatility.",
    "Discounted cash flow (DCF) values a company by estimating future cash flows and discounting them to present value. The discount rate reflects the required return. Terminal value captures cash flows beyond the explicit forecast.",
    "Double-entry bookkeeping records every transaction in at least two accounts. Debits equal credits. Assets equal liabilities plus equity. This fundamental equation ensures the books always balance.",
    "Dodd-Frank Act reformed financial regulation after the 2008 crisis. It created the CFPB for consumer protection, imposed stress tests on banks, and required derivatives to clear through central counterparties.",
    "The price-to-earnings (P/E) ratio compares a stock's price to its earnings per share. A high P/E suggests investors expect growth. Compare P/E within the same sector because different industries have different norms.",
    "Compound interest grows exponentially: A = P(1 + r/n)^(nt). More frequent compounding increases returns. The rule of 72 estimates doubling time: divide 72 by the annual rate. At 8%, money doubles in about 9 years.",
    "Put options give the right to sell at a strike price. They profit when prices fall. Protective puts insure a stock position against downside. The breakeven is the stock price minus the premium paid.",
    "Yield curves plot interest rates across different bond maturities. A normal curve slopes upward because longer bonds carry more risk. An inverted curve (short rates above long rates) has historically preceded recessions.",
    "Free cash flow equals operating cash flow minus capital expenditures. It represents the cash available to pay dividends, buy back shares, or reduce debt. Growing free cash flow is a sign of a healthy business.",
    "Hedge funds use leverage and derivatives to pursue absolute returns. Long-short equity buys undervalued stocks and shorts overvalued ones. Market neutral strategies aim to profit regardless of market direction.",
    "Beta measures a stock's volatility relative to the market. A beta of 1.2 means the stock is 20% more volatile than the market. Low-beta stocks are defensive. High-beta stocks amplify market moves in both directions.",
    "Tax-loss harvesting sells losing investments to offset capital gains. Wash sale rules prevent repurchasing the same security within 30 days. This strategy reduces the current year's tax bill while maintaining market exposure.",
    "The Black-Scholes model prices European options using the underlying price, strike, time to expiration, volatility, and risk-free rate. Implied volatility is the volatility that makes the model price match the market price.",
    "Revenue recognition under GAAP follows ASC 606: identify the contract, identify performance obligations, determine the price, allocate it, and recognize revenue when obligations are satisfied. This prevents premature revenue reporting.",
    "Sharpe ratio measures risk-adjusted return: (portfolio return minus risk-free rate) divided by standard deviation. A ratio above 1 is good. Above 2 is very good. It penalizes both upside and downside volatility equally.",
    "Central banks set monetary policy through interest rates and open market operations. Raising rates slows borrowing and spending to fight inflation. Lowering rates stimulates the economy. Quantitative easing buys bonds to inject liquidity.",
    "Dollar-cost averaging invests a fixed amount at regular intervals regardless of price. This buys more shares when prices are low and fewer when high. It reduces the risk of investing a lump sum at a market peak.",
    "Credit default swaps are insurance contracts on bond defaults. The buyer pays periodic premiums. The seller pays the face value if the bond defaults. CDS spreads indicate the market's perception of credit risk.",
    "Operating leverage measures how fixed costs amplify changes in revenue. A company with high fixed costs and low variable costs has high operating leverage. Small revenue changes produce large swings in profit.",
    "EBITDA (Earnings Before Interest, Taxes, Depreciation, and Amortization) approximates cash operating profit. It removes the effects of financing and accounting decisions. EV/EBITDA is a common valuation multiple for comparing companies.",
    "Market makers provide liquidity by continuously quoting bid and ask prices. They profit from the spread. In volatile markets, spreads widen to compensate for higher risk. High-frequency traders now perform much of this role.",
    "Convertible bonds pay interest like regular bonds but can convert into equity at a specified ratio. Investors benefit from upside if the stock rises. The conversion option makes convertibles cheaper to issue than straight debt.",
    "Internal rate of return (IRR) is the discount rate that makes a project's net present value zero. Compare IRR to the cost of capital: if IRR exceeds it, the project creates value. IRR can mislead with non-conventional cash flows.",
    "Basel III requires banks to hold minimum capital ratios. Tier 1 capital (common equity) must be at least 6% of risk-weighted assets. The leverage ratio adds a non-risk-weighted floor. Liquidity coverage ratios ensure short-term resilience.",
    "Dividend discount model values a stock as the present value of all future dividends. The Gordon growth model simplifies this for constant growth: P = D1 / (r - g). It works best for mature, stable dividend payers.",
    "Volatility skew shows implied volatility varying across strike prices. Out-of-the-money puts typically have higher implied volatility than calls. This reflects demand for downside protection and the fat-tailed nature of stock returns.",
    "The Modigliani-Miller theorem states that in perfect markets, a firm's value is independent of its capital structure. Debt and equity are just different claims on the same cash flows. Taxes and bankruptcy costs break this irrelevance.",
    "Futures contracts obligate both parties to trade at a set price on a future date. They are standardized and traded on exchanges. Daily mark-to-market settles gains and losses through margin accounts.",
    "Working capital is current assets minus current liabilities. It measures short-term liquidity. Too little means the company might struggle to pay bills. Too much means capital is sitting idle instead of generating returns.",
    "The capital asset pricing model (CAPM) says expected return equals the risk-free rate plus beta times the market risk premium. It implies only systematic (market) risk is rewarded. Diversifiable risk earns no extra return.",
    "Sarbanes-Oxley Act requires public companies to maintain internal controls over financial reporting. CEOs and CFOs personally certify the accuracy of financial statements. Violations carry criminal penalties.",
    "Monte Carlo simulation models uncertainty by running thousands of random scenarios. Each scenario samples from probability distributions for key variables. The results show the distribution of possible outcomes, not just a single estimate.",
    "Cost of equity is estimated using CAPM or the dividend growth model. WACC (weighted average cost of capital) blends debt and equity costs by their proportions. Use WACC as the discount rate for firm-level valuation.",
    "Arbitrage exploits price differences for the same asset in different markets. Pure arbitrage is riskless profit. Statistical arbitrage bets on mean reversion of correlated securities. Transaction costs and execution risk limit arbitrage.",
    "Accounts receivable turnover measures how quickly a company collects payments. Divide revenue by average receivables. Higher turnover means faster collection. Days sales outstanding converts this to average collection days.",
    "Index funds passively track a market index like the S&P 500. They charge low fees because no active management is needed. Most active managers fail to beat their benchmark index after fees over long periods.",
    "Preferred stock pays a fixed dividend and has priority over common stock in liquidation. It usually does not carry voting rights. Preferred shares behave like a hybrid between bonds and equity.",
    "The efficient market hypothesis says prices reflect all available information. In the strong form, even insider information is priced in. In the semi-strong form, all public information is reflected. Anomalies challenge these claims.",
    "Greeks measure option sensitivity. Delta is sensitivity to underlying price. Gamma is the rate of delta change. Theta is time decay. Vega is sensitivity to implied volatility. Rho is sensitivity to interest rates.",
    "A leveraged buyout (LBO) acquires a company using mostly debt. The target's assets and cash flows secure the loans. Private equity firms use LBOs to take public companies private, improve operations, and exit at a profit.",
    "Amortization spreads the cost of an intangible asset over its useful life. Depreciation does the same for tangible assets. Both are non-cash charges that reduce reported earnings but do not affect cash flow.",
    "Behavioral finance studies how psychological biases affect investment decisions. Loss aversion makes losses feel twice as painful as equivalent gains. Anchoring fixes expectations to irrelevant reference points. Herding follows the crowd.",
    "Real options apply option pricing theory to capital budgeting. The option to delay, expand, or abandon a project has value. Traditional NPV analysis ignores this flexibility. Real options capture the value of managerial adaptability.",
    "Sovereign bonds are debt issued by national governments. US Treasuries are considered risk-free. German Bunds are the eurozone benchmark. Sovereign credit risk depends on fiscal health, currency control, and political stability.",
    "Structured products package derivatives with traditional investments. Collateralized debt obligations (CDOs) pool bonds and issue tranches with different risk levels. Senior tranches absorb losses last but offer lower yields.",
    "Return on equity (ROE) measures profitability relative to shareholder investment. It equals net income divided by equity. The DuPont decomposition breaks ROE into profit margin, asset turnover, and leverage.",
    "Venture capital funds invest in early-stage startups with high growth potential. They take equity stakes and provide guidance. Returns follow a power law: a few big winners offset many failures. Fund life is typically 10 years.",
    "Foreign exchange markets trade currencies in pairs like EUR/USD. The bid is what dealers pay to buy the base currency. The ask is what they charge to sell it. Daily volume exceeds $6 trillion.",
    "Accrual accounting recognizes revenue when earned and expenses when incurred, regardless of cash timing. Cash accounting records transactions when cash changes hands. GAAP requires accrual for public companies.",
    "The Kelly criterion calculates the optimal bet size: f = (bp - q) / b, where b is the odds, p is win probability, and q is loss probability. Full Kelly is aggressive; many investors use half Kelly for lower volatility.",
    "Duration matching aligns the interest rate sensitivity of assets and liabilities. Insurance companies and pension funds use this to immunize their portfolios. Convexity adjustments improve accuracy for large rate changes.",
    "Environmental, social, and governance (ESG) investing screens companies on sustainability criteria. Proponents argue ESG reduces long-term risk. Critics say it constrains the opportunity set. Measurement standards are still evolving.",
    "Financial covenants in loan agreements restrict borrower behavior. Maintenance covenants require ongoing compliance with financial ratios. Incurrence covenants only apply when the borrower takes specific actions like issuing new debt.",
    "Gap analysis measures the mismatch between rate-sensitive assets and liabilities across time buckets. A positive gap means assets reprice faster, benefiting from rising rates. Banks use gap analysis for interest rate risk management.",
    "Commodity futures let producers and consumers lock in prices. A wheat farmer sells futures to guarantee revenue. A bakery buys futures to fix input costs. Speculators provide liquidity by taking the other side.",
    "Net asset value (NAV) is the per-share value of a fund's holdings minus liabilities. Mutual funds are priced at NAV daily. Closed-end funds trade at premiums or discounts to NAV on exchanges.",
    "Securitization pools illiquid assets like mortgages into tradable securities. Mortgage-backed securities pass through borrower payments to investors. Tranching creates senior and junior claims with different risk-return profiles.",
    "Stock buybacks return cash to shareholders by reducing shares outstanding. This increases earnings per share mechanically. Companies prefer buybacks when they believe shares are undervalued or want tax-efficient capital returns.",
    "Private credit provides loans to companies outside the banking system. Direct lending funds offer term loans to middle-market borrowers. Yields are higher than public bonds to compensate for illiquidity and credit risk.",
    "Margin trading borrows money from a broker to buy securities. Initial margin requirements set the minimum equity percentage. Maintenance margin triggers margin calls if the account value drops too far.",
]

MEDICINE_MEMORIES = [
    "The heart has four chambers: right and left atria receive blood, right and left ventricles pump it out. Deoxygenated blood flows through the pulmonary circuit to the lungs. Oxygenated blood flows through the systemic circuit to the body.",
    "Pharmacokinetics describes how the body processes drugs: absorption, distribution, metabolism, and excretion (ADME). First-pass metabolism in the liver can significantly reduce oral bioavailability before the drug reaches systemic circulation.",
    "The complete blood count (CBC) measures red cells, white cells, and platelets. Elevated white cells suggest infection or inflammation. Low hemoglobin indicates anemia. Platelet count below 150,000 is thrombocytopenia.",
    "Laparoscopic surgery uses small incisions and a camera to operate. Carbon dioxide inflates the abdomen for visibility. Benefits include less pain, shorter hospital stays, and faster recovery compared to open surgery.",
    "Atherosclerosis is the buildup of fatty plaques in arterial walls. It narrows the lumen and restricts blood flow. Plaque rupture triggers thrombosis. This process underlies heart attacks and ischemic strokes.",
    "The immune system has innate and adaptive branches. Innate immunity responds immediately with neutrophils, macrophages, and complement. Adaptive immunity develops over days with T cells and B cells that are specific to each pathogen.",
    "The blood-brain barrier (BBB) is formed by tight junctions between endothelial cells of brain capillaries. It prevents most drugs and pathogens from entering the brain. Lipophilic molecules cross more easily than hydrophilic ones.",
    "The left ventricle pumps oxygenated blood through the aorta to the body. Its walls are thicker than the right ventricle because systemic pressure is higher. Left ventricular hypertrophy results from chronic pressure overload.",
    "Antibiotics target bacterial-specific structures. Beta-lactams inhibit cell wall synthesis. Fluoroquinolones block DNA gyrase. Macrolides inhibit ribosomal protein synthesis. Using the wrong class promotes resistance.",
    "MRI uses magnetic fields and radiofrequency pulses to create detailed soft tissue images. T1-weighted images show anatomy clearly. T2-weighted images highlight fluid and edema. No ionizing radiation is involved.",
    "Appendicitis presents with periumbilical pain that migrates to the right lower quadrant. McBurney's point tenderness is classic. Elevated WBC and CT imaging confirm diagnosis. Treatment is appendectomy, usually laparoscopic.",
    "T cells mature in the thymus and mediate cellular immunity. CD4+ helper T cells coordinate immune responses. CD8+ cytotoxic T cells kill infected cells directly. T cell deficiency, as in HIV, causes opportunistic infections.",
    "Multiple sclerosis demyelinates neurons in the brain and spinal cord. The immune system attacks myelin sheaths, disrupting nerve signal conduction. Symptoms include vision problems, weakness, and numbness. MRI shows white matter lesions.",
    "The sinoatrial (SA) node is the heart's natural pacemaker. It generates electrical impulses at 60-100 beats per minute. The impulse travels through the AV node, bundle of His, and Purkinje fibers to coordinate contraction.",
    "NSAIDs (nonsteroidal anti-inflammatory drugs) inhibit cyclooxygenase enzymes. COX-1 inhibition reduces platelet aggregation and increases gastric ulcer risk. COX-2 inhibition provides anti-inflammatory and analgesic effects.",
    "Chest X-ray is the first imaging study for respiratory complaints. Look for infiltrates (pneumonia), effusions (fluid), cardiomegaly (enlarged heart), and pneumothorax (collapsed lung). AP and lateral views provide different information.",
    "Tourniquets control life-threatening limb hemorrhage. Apply proximal to the wound and tighten until bleeding stops. Modern evidence supports tourniquet use in civilian trauma. Note the time of application.",
    "Neutrophils are the first responders to bacterial infection. They engulf pathogens through phagocytosis and kill them with reactive oxygen species. A left shift (increased band forms) on the CBC indicates acute bacterial infection.",
    "Parkinson's disease results from dopaminergic neuron loss in the substantia nigra. Cardinal symptoms are tremor at rest, rigidity, bradykinesia, and postural instability. Levodopa replaces dopamine but loses effectiveness over time.",
    "Atrial fibrillation is an irregular, often rapid heart rhythm originating in the atria. It increases stroke risk fivefold. Anticoagulation reduces stroke risk. Rate control or rhythm control manages symptoms.",
    "The liver performs hundreds of functions including detoxification, protein synthesis, and bile production. The cytochrome P450 enzyme family metabolizes most drugs. Liver failure impairs drug clearance and coagulation.",
    "Type 2 diabetes involves insulin resistance followed by beta cell failure. Elevated blood glucose damages blood vessels, nerves, kidneys, and eyes over time. HbA1c measures average blood glucose over three months.",
    "CT scans combine X-rays from multiple angles into cross-sectional images. Contrast dye enhances vascular structures and lesions. CT is fast, making it ideal for trauma and stroke. Radiation exposure limits repeat use.",
    "Anesthesia suppresses consciousness, pain, and movement during surgery. General anesthesia uses inhaled or IV agents to induce unconsciousness. Regional anesthesia blocks nerve conduction to a specific area. Monitor vital signs continuously.",
    "Pneumonia is infection of the lung parenchyma. Community-acquired pneumonia is often caused by Streptococcus pneumoniae. Hospital-acquired pneumonia involves resistant organisms like MRSA and Pseudomonas. Treat based on likely pathogen and severity.",
    "Antibodies (immunoglobulins) are proteins produced by B cells. IgG is the most abundant and crosses the placenta. IgM is the first response to infection. IgE mediates allergic reactions. IgA protects mucosal surfaces.",
    "Stroke has two types: ischemic (blocked vessel, 85% of cases) and hemorrhagic (bleeding). The FAST mnemonic checks Face drooping, Arm weakness, Speech difficulty, Time to call emergency. Thrombolytics must be given within 4.5 hours for ischemic stroke.",
    "Hemoglobin carries oxygen in red blood cells. Each molecule binds four oxygen molecules. The oxygen-hemoglobin dissociation curve is sigmoidal. A right shift (higher CO2, lower pH, higher temperature) releases more oxygen to tissues.",
    "Renal function is measured by glomerular filtration rate (GFR). Creatinine clearance estimates GFR. Normal GFR is above 90 mL/min. Chronic kidney disease is staged from 1 to 5 based on declining GFR. Stage 5 requires dialysis or transplant.",
    "Sepsis is a life-threatening organ dysfunction caused by dysregulated host response to infection. The SOFA score quantifies organ dysfunction. Treatment follows the Surviving Sepsis Campaign: early antibiotics, fluid resuscitation, and source control.",
    "The brachial plexus is a network of nerves from C5-T1 that innervates the upper extremity. Erb's palsy affects upper roots (C5-C6) causing waiter's tip position. Klumpke's palsy affects lower roots (C8-T1) causing claw hand.",
    "Warfarin inhibits vitamin K-dependent clotting factors (II, VII, IX, X). Monitor with INR, targeting 2-3 for most indications. Numerous drug and food interactions affect its metabolism. Vitamin K reverses its effect.",
    "Alzheimer's disease is the most common cause of dementia. Amyloid plaques and neurofibrillary tangles accumulate in the brain. Memory loss is the earliest symptom. Cholinesterase inhibitors provide modest symptomatic benefit.",
    "Pulmonary embolism occurs when a blood clot travels to the lungs. Symptoms include sudden dyspnea, pleuritic chest pain, and tachycardia. CT pulmonary angiography is the diagnostic standard. Anticoagulation is the primary treatment.",
    "Insulin regulates blood glucose by promoting cellular uptake and glycogen storage. Type 1 diabetes results from autoimmune destruction of pancreatic beta cells. Patients require exogenous insulin for survival.",
    "The Glasgow Coma Scale rates consciousness from 3 to 15. It measures eye opening (1-4), verbal response (1-5), and motor response (1-6). A score below 8 indicates severe brain injury requiring intubation.",
    "Hypertension is sustained blood pressure above 130/80 mmHg. It is a major risk factor for stroke, heart attack, and kidney disease. First-line treatments include ACE inhibitors, ARBs, calcium channel blockers, and thiazide diuretics.",
    "The vagus nerve (cranial nerve X) controls parasympathetic functions of the heart, lungs, and digestive tract. Vagal stimulation slows heart rate. Vagus nerve damage affects swallowing and voice. It is the longest cranial nerve.",
    "Asthma is reversible airway obstruction with inflammation and bronchospasm. Triggers include allergens, exercise, and cold air. Inhaled corticosteroids reduce inflammation. Short-acting beta agonists (albuterol) provide acute relief.",
    "Bone fractures are classified as open (skin broken) or closed, displaced or non-displaced, and by pattern (transverse, oblique, spiral, comminuted). X-rays in two views diagnose most fractures. Treatment depends on location and severity.",
    "The complement system is a cascade of plasma proteins that enhance immune defense. The classical pathway is activated by antibody-antigen complexes. The alternative pathway activates spontaneously on pathogen surfaces. Terminal components form the membrane attack complex.",
    "Epilepsy is recurrent unprovoked seizures. Generalized seizures affect both hemispheres. Focal seizures start in one area. EEG records electrical brain activity. First-line anticonvulsants include levetiracetam, valproate, and lamotrigine.",
    "The renin-angiotensin-aldosterone system (RAAS) regulates blood pressure and fluid balance. Renin converts angiotensinogen to angiotensin I. ACE converts it to angiotensin II, a potent vasoconstrictor. Aldosterone promotes sodium retention.",
    "Colonoscopy examines the large intestine with a flexible camera. It screens for colorectal cancer starting at age 45. Polyps found during the procedure are removed immediately. Bowel preparation ensures clear visualization.",
    "Thyroid hormones (T3 and T4) regulate metabolism. Hypothyroidism causes fatigue, weight gain, and cold intolerance. Hyperthyroidism causes weight loss, heat intolerance, and tremor. TSH is the primary screening test.",
    "Platelets form the initial plug at a wound site through adhesion and aggregation. Von Willebrand factor bridges platelets to exposed collagen. Aspirin irreversibly inhibits platelet cyclooxygenase for the platelet's entire lifespan.",
    "COPD (chronic obstructive pulmonary disease) includes emphysema and chronic bronchitis. Smoking is the primary cause. Spirometry shows reduced FEV1/FVC ratio. Long-acting bronchodilators and inhaled steroids manage symptoms.",
    "The cranial nerves are twelve pairs that emerge from the brainstem. The olfactory (I) and optic (II) are sensory. The oculomotor (III), trochlear (IV), and abducens (VI) control eye movement. The facial (VII) controls facial expression.",
    "Anaphylaxis is a severe, systemic allergic reaction. IgE-mediated mast cell degranulation releases histamine. Symptoms include airway edema, hypotension, and urticaria. Epinephrine is the first-line treatment. Administer intramuscularly.",
    "Electrolyte imbalances affect nerve and muscle function. Hyperkalemia causes cardiac arrhythmias. Hyponatremia causes confusion and seizures. Hypocalcemia causes tetany and Chvostek sign. Correct slowly to avoid complications.",
    "Rheumatoid arthritis is an autoimmune disease attacking synovial joints. It causes symmetric joint inflammation, pain, and eventual destruction. Rheumatoid factor and anti-CCP antibodies aid diagnosis. DMARDs like methotrexate slow progression.",
    "The meninges are three membranes covering the brain and spinal cord. The dura mater is tough and protective. The arachnoid is web-like. The pia mater adheres to brain tissue. Meningitis inflames these layers.",
    "Sickle cell disease results from a single amino acid substitution in hemoglobin. HbS polymerizes under low oxygen, distorting red cells into sickle shapes. Vaso-occlusive crises cause severe pain. Hydroxyurea reduces crisis frequency.",
    "Deep vein thrombosis (DVT) is a blood clot in a deep vein, usually in the legs. Risk factors include immobility, surgery, and cancer. Duplex ultrasound diagnoses DVT. Treatment is anticoagulation to prevent pulmonary embolism.",
    "The lymphatic system returns interstitial fluid to the bloodstream and houses immune cells. Lymph nodes filter pathogens. The spleen filters blood and recycles old red cells. Lymphedema results from lymphatic obstruction.",
    "Proton pump inhibitors (PPIs) block gastric acid secretion by inhibiting H+/K+ ATPase. They treat GERD, peptic ulcers, and Zollinger-Ellison syndrome. Long-term use increases risk of C. difficile infection and osteoporosis.",
    "The peripheral nervous system includes 31 pairs of spinal nerves. Dermatomes map sensory areas to specific nerve roots. L4 supplies the medial leg, L5 the lateral leg, S1 the sole. Testing dermatomes localizes spinal lesions.",
    "CRISPR-Cas9 edits genes by cutting DNA at a specific sequence guided by RNA. The cell's repair mechanisms then modify the gene. Clinical applications include sickle cell disease and certain cancers. Off-target edits remain a concern.",
    "Biomarkers aid cardiac diagnosis. Troponin rises within hours of myocardial injury and is highly specific. BNP elevates in heart failure. CK-MB was the former gold standard for MI but troponin has replaced it.",
    "The gut microbiome contains trillions of bacteria that influence digestion, immunity, and metabolism. Dysbiosis is linked to inflammatory bowel disease, obesity, and even mental health. Probiotics and fecal transplant aim to restore balance.",
    "Opioid receptors (mu, delta, kappa) mediate pain relief, euphoria, and respiratory depression. Morphine and fentanyl are mu agonists. Naloxone reverses opioid overdose by competitive antagonism. Tolerance develops with chronic use.",
    "Acute myocardial infarction results from coronary artery occlusion. STEMI shows ST elevation on ECG and requires emergent catheterization. NSTEMI has troponin elevation without ST elevation. Both damage myocardium irreversibly.",
    "The diaphragm is the primary muscle of respiration. Contraction flattens it, expanding the thorax and creating negative pressure for inhalation. The phrenic nerve (C3-C5) innervates it. Paralysis causes respiratory compromise.",
    "Immunosuppressants prevent organ transplant rejection. Calcineurin inhibitors (tacrolimus, cyclosporine) block T cell activation. Anti-metabolites (mycophenolate) prevent lymphocyte proliferation. Balance suppression against infection risk.",
]

# ---------------------------------------------------------------------------
# Bridge memory definitions (50 cross-topic memories)
# ---------------------------------------------------------------------------

BRIDGE_MEMORIES = [
    # python + medicine
    ("python", "medicine", "Bioinformatics uses Python to analyze genomic data. Libraries like Biopython parse DNA sequences and protein structures. Pandas DataFrames organize patient cohort data for statistical analysis."),
    ("python", "medicine", "Electronic health records use Python backends for data processing. Natural language processing extracts diagnoses from clinical notes. Flask and FastAPI serve medical decision support APIs."),
    ("python", "medicine", "Medical imaging pipelines use Python's SimpleITK and nibabel to load DICOM and NIfTI files. Numpy arrays represent volumetric scans for preprocessing before deep learning analysis."),
    # ml + medicine
    ("ml", "medicine", "Neural networks were inspired by biological neurons that fire when input exceeds a threshold. The perceptron model mimics synaptic connections. Modern architectures have diverged far from biological plausibility."),
    ("ml", "medicine", "Deep learning detects diabetic retinopathy from retinal fundus images. CNNs trained on labeled scans achieve specialist-level accuracy. This enables screening in regions without ophthalmologists."),
    ("ml", "medicine", "Drug discovery uses machine learning to predict molecular binding affinity. Graph neural networks represent molecular structure. Models screen millions of compounds virtually before expensive lab testing."),
    ("ml", "medicine", "Medical image segmentation uses U-Net architectures to delineate tumors and organs. Skip connections preserve spatial detail. Data augmentation compensates for the small size of annotated medical datasets."),
    # python + ml
    ("python", "ml", "PyTorch tensors are the fundamental data structure for deep learning in Python. They support automatic differentiation for gradient computation. GPU acceleration via CUDA makes training practical."),
    ("python", "ml", "Scikit-learn provides classical machine learning algorithms with a consistent Python API. Fit a model with model.fit(X, y) and predict with model.predict(X). Pipelines chain preprocessing and modeling steps."),
    ("python", "ml", "Jupyter notebooks combine code, visualizations, and text for ML experimentation. Run cells interactively to iterate on models. Use nbconvert to export results. Notebooks are standard in data science workflows."),
    # finance + physics
    ("finance", "physics", "Quantitative finance uses Monte Carlo simulation to price complex derivatives. Random walks model stock price paths. The simulation runs thousands of scenarios and averages the payoffs."),
    ("finance", "physics", "Brownian motion from physics models stock price movements. The Wiener process describes random continuous paths. Geometric Brownian motion adds drift and volatility to model log-normal price distributions."),
    ("finance", "physics", "The heat equation from thermodynamics is mathematically identical to the Black-Scholes PDE for option pricing. Both describe diffusion processes. Quantitative analysts apply physics methods to financial models."),
    # finance + ml
    ("finance", "ml", "Algorithmic trading uses reinforcement learning agents to make buy and sell decisions. The agent learns a policy that maximizes risk-adjusted returns. Reward shaping penalizes drawdowns and excessive turnover."),
    ("finance", "ml", "Fraud detection models use gradient boosted trees on transaction features. Anomaly detection flags unusual patterns. The extreme class imbalance requires oversampling, SMOTE, or cost-sensitive learning."),
    ("finance", "ml", "Credit scoring predicts default probability using logistic regression and ensemble methods. Features include payment history, credit utilization, and account age. Model interpretability is legally required under fair lending laws."),
    # sysadmin + python
    ("sysadmin", "python", "Ansible modules for server automation are written in Python. Custom modules accept parameters as JSON and return results to the playbook. The paramiko library handles SSH connections in pure Python."),
    ("sysadmin", "python", "Python scripts automate log analysis and monitoring. Parse structured logs with the json module and unstructured logs with regex. Schedule with cron or systemd timers to run checks periodically."),
    ("sysadmin", "python", "Docker SDK for Python controls containers programmatically. Pull images, start containers, and read logs through the API. This enables building deployment tools and CI/CD pipelines in Python."),
    # sysadmin + ml
    ("sysadmin", "ml", "GPU cluster management for ML training requires CUDA drivers, NVIDIA container toolkit, and Kubernetes device plugins. Schedule GPU jobs with resource limits. Monitor utilization with nvidia-smi and Prometheus exporters."),
    ("sysadmin", "ml", "MLflow tracks experiments, models, and deployments. The tracking server stores metrics, parameters, and artifacts. Model registry manages versions. Serve models with MLflow's built-in REST API or export to containers."),
    # cooking + physics
    ("cooking", "physics", "Sous vide cooking applies precise thermodynamics. Water's high heat capacity ensures stable temperature. Protein denaturation occurs at specific temperatures: collagen converts to gelatin between 150-170F."),
    ("cooking", "physics", "Pressure cookers raise the boiling point of water by increasing vapor pressure. At 15 PSI above atmospheric, water boils at 250F. Higher temperature speeds the Maillard reaction and reduces cooking time."),
    # cooking + medicine
    ("cooking", "medicine", "Nutrient bioavailability depends on food preparation. Cooking tomatoes increases lycopene absorption. Fermenting grains reduces phytic acid that blocks mineral absorption. Vitamin C is destroyed by prolonged heating."),
    ("cooking", "medicine", "Food allergies involve IgE-mediated immune responses to specific proteins. The eight major allergens are milk, eggs, peanuts, tree nuts, wheat, soy, fish, and shellfish. Cross-contamination requires strict kitchen protocols."),
    # music + physics
    ("music", "physics", "Musical intervals correspond to frequency ratios. An octave doubles the frequency. A perfect fifth has a 3:2 ratio. Equal temperament divides the octave into 12 equal semitones using the twelfth root of two."),
    ("music", "physics", "Room acoustics follow wave physics. Standing waves create bass buildup at room modes. The Schroeder frequency separates modal behavior from statistical behavior. Absorption coefficients vary with frequency and material."),
    ("music", "physics", "Instrument resonance follows the physics of vibrating strings and air columns. Guitar body shape amplifies specific frequencies. Brass instruments use harmonic series of a tube. Drum heads vibrate in two-dimensional modes."),
    # music + ml
    ("music", "ml", "Music generation models use transformers trained on symbolic MIDI data. The model predicts the next note given previous context. Temperature sampling controls randomness. Fine-tuning on specific genres produces stylistically coherent output."),
    ("music", "ml", "Audio source separation uses deep neural networks to isolate vocals, drums, bass, and other instruments from a mix. Models like Demucs use encoder-decoder architectures trained on multitrack recordings."),
    # cooking + finance
    ("cooking", "finance", "Restaurant food costing calculates the ratio of ingredient cost to menu price. Target 28-32% food cost for profitability. Track actual versus theoretical usage to identify waste. Recipe costing cards standardize portions."),
    ("cooking", "finance", "Commodity futures for wheat, sugar, and coffee affect food supply chain costs. Restaurants hedge ingredient prices with forward contracts. Seasonal price fluctuations influence menu planning."),
    # medicine + physics
    ("medicine", "physics", "Radiation therapy uses high-energy photons and particles to destroy cancer cells. Linear accelerators produce X-rays. Proton therapy deposits energy at a precise depth (Bragg peak), sparing surrounding tissue."),
    ("medicine", "physics", "MRI exploits nuclear magnetic resonance of hydrogen protons. A strong magnetic field aligns proton spins. Radiofrequency pulses tip them out of alignment. Relaxation signals create tissue contrast without radiation."),
    ("medicine", "physics", "Ultrasound uses piezoelectric transducers that convert electrical signals to sound waves above 20kHz. Reflections at tissue boundaries create images. Doppler ultrasound measures blood flow velocity using the frequency shift of reflected waves."),
    # sysadmin + finance
    ("sysadmin", "finance", "Financial trading systems require ultra-low latency infrastructure. Kernel bypass networking with DPDK eliminates OS overhead. Co-location places servers in exchange data centers. Microsecond advantages determine profitability."),
    ("sysadmin", "finance", "PCI-DSS compliance mandates network segmentation, encryption, and access controls for payment card data. Firewalls isolate cardholder data environments. Regular vulnerability scans and penetration tests are required."),
    # sysadmin + cooking
    ("sysadmin", "cooking", "Smart kitchen systems use IoT sensors and Linux-based controllers. Raspberry Pi monitors fermentation temperature and pH. Systemd timers trigger alerts when conditions drift. MQTT brokers relay sensor data to dashboards."),
    # music + medicine
    ("music", "medicine", "Music therapy activates neural pathways for motor recovery after stroke. Rhythmic auditory stimulation synchronizes gait patterns. Melodic intonation therapy helps aphasia patients regain speech through singing."),
    ("music", "medicine", "Noise-induced hearing loss damages cochlear hair cells irreversibly. Sound levels above 85 dB cause progressive damage. Musicians use attenuating earplugs that reduce volume evenly across frequencies."),
    # python + finance
    ("python", "finance", "QuantLib provides financial derivative pricing in Python. It implements interest rate models, option pricing, and fixed income analytics. The library wraps high-performance C++ with Pythonic interfaces."),
    ("python", "finance", "Pandas was originally developed for quantitative finance at a hedge fund. DataFrames handle time-series data with DatetimeIndex. Resampling, rolling windows, and groupby operations support financial analysis workflows."),
    # python + cooking
    ("python", "cooking", "Recipe scaling calculators use Python to adjust ingredient quantities. Linear scaling works for most ingredients but yeast, salt, and leavening require non-linear adjustments based on baker's percentages."),
    # ml + physics
    ("ml", "physics", "Physics-informed neural networks (PINNs) embed differential equations into the loss function. The network learns solutions that satisfy both data and physical laws. This reduces data requirements for scientific simulations."),
    ("ml", "physics", "Particle physics uses gradient boosted decision trees to classify collision events at the LHC. The Higgs boson discovery in 2012 relied on machine learning to separate signal from background noise."),
    # ml + cooking
    ("ml", "cooking", "Computer vision models identify ingredients from food photos. CNNs trained on recipe datasets estimate nutritional content. Object detection localizes individual items on a plate for automated dietary tracking."),
    # music + finance
    ("music", "finance", "Music royalty valuation uses discounted cash flow models. Streaming revenue is projected based on historical play counts and platform growth. Catalog acquisitions are priced at 15-30x annual net publisher share."),
    # sysadmin + medicine
    ("sysadmin", "medicine", "Hospital IT infrastructure requires HIPAA-compliant network segmentation. Medical devices on separate VLANs communicate through monitored firewalls. HL7 FHIR APIs exchange patient data between electronic health record systems."),
    # additional bridges to reach 50
    ("cooking", "ml", "Flavor pairing algorithms use collaborative filtering to suggest ingredient combinations. Models trained on recipe databases discover non-obvious pairings. Cosine similarity between ingredient flavor compound vectors predicts compatibility."),
    ("sysadmin", "physics", "Data center cooling follows thermodynamics principles. Hot aisle containment directs waste heat to CRAC units. Liquid cooling loops use specific heat capacity of water to remove 4x more heat per volume than air cooling."),
]

# ---------------------------------------------------------------------------
# Query definitions per topic (50 each)
# ---------------------------------------------------------------------------

def _build_topic_queries() -> dict[str, list[str]]:
    return {
        "python": [
            "How do Python decorators work?",
            "What is the difference between classmethod and staticmethod?",
            "How does asyncio event loop schedule coroutines?",
            "What is the purpose of __slots__ in Python classes?",
            "How do you create a Python package with pyproject.toml?",
            "What are type hints and how does mypy use them?",
            "How does pytest discover and run test functions?",
            "What is FastAPI and how does it handle validation?",
            "How does defaultdict simplify data aggregation?",
            "What is the walrus operator in Python?",
            "How do abstract base classes work?",
            "What is the descriptor protocol in Python?",
            "How do generator expressions save memory?",
            "What is the difference between __repr__ and __str__?",
            "How does Python's asyncio.gather work?",
            "What is the purpose of functools.lru_cache?",
            "How do context managers work in Python?",
            "What is structural pattern matching in Python 3.10?",
            "How do you use typing.Protocol for duck typing?",
            "What are entry points in Python packaging?",
            "How does the itertools module help with iteration?",
            "What is the difference between multiprocessing and threading?",
            "How do dataclasses reduce boilerplate code?",
            "What is the singledispatch decorator used for?",
            "How does Python handle multiple inheritance?",
            "What are async generators and when to use them?",
            "How do you parametrize tests in pytest?",
            "What is Django's ORM and how does it map models?",
            "How does heapq implement a priority queue?",
            "What is the purpose of the weakref module?",
            "How do closures capture variables in Python?",
            "What is the inspect module used for?",
            "How does pathlib improve file path handling?",
            "What are named tuples and when to use them?",
            "How do you mock objects in Python tests?",
            "What is the struct module for?",
            "How do Enum classes prevent magic numbers?",
            "What is the ChainMap data structure?",
            "How does the bisect module maintain sorted lists?",
            "What is the collections.Counter class?",
            "How do async context managers work?",
            "What is the purpose of __init_subclass__?",
            "How does the re module handle regular expressions?",
            "What are exception groups in Python 3.11?",
            "How does the logging module hierarchy work?",
            "What is the graphlib TopologicalSorter?",
            "How do list comprehensions differ from generator expressions?",
            "What is the tomllib module for?",
            "How do f-strings handle formatting?",
            "What is the role of __getattr__ in attribute access?",
        ],
        "ml": [
            "How does a basic training loop work in deep learning?",
            "What is cross-entropy loss used for?",
            "How do residual connections help train deep networks?",
            "What is the transformer self-attention mechanism?",
            "How do convolutional layers detect features?",
            "What is stochastic gradient descent with momentum?",
            "How does dropout prevent overfitting?",
            "What metrics evaluate classification models?",
            "What is transfer learning and when is it useful?",
            "How does mixed precision training save memory?",
            "What is the difference between BERT and GPT?",
            "How do batch normalization layers work?",
            "What is the Adam optimizer and why is it popular?",
            "How do GANs generate images?",
            "What is the purpose of learning rate schedulers?",
            "How does data augmentation improve generalization?",
            "What is the attention mechanism in neural networks?",
            "How do ROC curves evaluate classifiers?",
            "What is knowledge distillation?",
            "How does gradient clipping prevent exploding gradients?",
            "What are variational autoencoders?",
            "How does Flash attention reduce memory usage?",
            "What is LoRA for fine-tuning language models?",
            "How do depthwise separable convolutions work?",
            "What is the triplet loss function?",
            "How does early stopping work?",
            "What is the difference between precision and recall?",
            "How do diffusion models generate images?",
            "What is positional encoding in transformers?",
            "How does quantization reduce model size?",
            "What is contrastive learning?",
            "How does the softmax function work?",
            "What is the bias-variance tradeoff?",
            "How does federated learning train without centralizing data?",
            "What is neural architecture search?",
            "How do sparse attention patterns reduce cost?",
            "What is label smoothing?",
            "How does curriculum learning order training examples?",
            "What is the KL divergence loss?",
            "How does gradient accumulation simulate larger batches?",
            "What are vision transformers (ViT)?",
            "How do mixture of experts models route inputs?",
            "What is RLHF for language model alignment?",
            "How does weight initialization affect training?",
            "What is the BLEU score for text generation?",
            "How do class imbalance techniques work?",
            "What is the focal loss function?",
            "How does self-supervised learning work?",
            "What is model pruning?",
            "How does tokenization work for language models?",
        ],
        "sysadmin": [
            "How does TCP establish a connection?",
            "What are systemd unit files and how do they work?",
            "How does UFW configure firewall rules?",
            "What is Docker and how do containers work?",
            "How does Prometheus collect and query metrics?",
            "What is SSH key authentication?",
            "How does DNS name resolution work?",
            "What is Nginx load balancing?",
            "How do Linux file permissions work?",
            "What is LVM and how does it manage storage?",
            "How do network namespaces isolate containers?",
            "What is Ansible and how do playbooks work?",
            "How does Kubernetes orchestrate containers?",
            "What is ZFS and what are its features?",
            "How does Fail2ban protect against brute force?",
            "What is Wireguard VPN?",
            "How does Let's Encrypt automate TLS certificates?",
            "What is the ELK stack for log management?",
            "How do cron jobs schedule tasks?",
            "What is Docker Compose?",
            "How does HAProxy handle load balancing?",
            "What is the purpose of Linux cgroups?",
            "How does rsync synchronize files?",
            "What is SSH tunneling used for?",
            "How do iptables chains process packets?",
            "What is Terraform for infrastructure as code?",
            "How does Grafana visualize monitoring data?",
            "What is Podman and how is it different from Docker?",
            "How does SELinux enforce access control?",
            "What is etcd used for in Kubernetes?",
            "How does NFS share files across machines?",
            "What is AppArmor security profiling?",
            "How does tmux manage terminal sessions?",
            "What is BGP routing?",
            "How does logrotate prevent disk exhaustion?",
            "What is TCP BBR congestion control?",
            "How do Docker volumes persist data?",
            "What is CoreDNS in Kubernetes?",
            "How does Nginx reverse proxy work?",
            "What is the Linux OOM killer?",
            "How does strace debug processes?",
            "What is TLS 1.3 and how does it improve security?",
            "How do RAID arrays provide redundancy?",
            "What is Ceph distributed storage?",
            "How does inotify watch filesystem events?",
            "What is Keepalived VRRP?",
            "How does the /proc filesystem expose kernel info?",
            "What is disk I/O scheduling in Linux?",
            "How do Linux kernel modules work?",
            "What is journald structured logging?",
        ],
        "physics": [
            "What is Newton's second law of motion?",
            "How does the first law of thermodynamics work?",
            "What is Coulomb's law for electrostatic force?",
            "What is the Heisenberg uncertainty principle?",
            "How does time dilation work in special relativity?",
            "What is Snell's law of refraction?",
            "How do standing waves form?",
            "What is nuclear binding energy?",
            "How is momentum conserved in collisions?",
            "What is entropy in thermodynamics?",
            "How do Maxwell's equations unify electromagnetism?",
            "What is quantum tunneling?",
            "How does general relativity describe gravity?",
            "What causes diffraction of waves?",
            "What is the Doppler effect?",
            "How does Hooke's law describe springs?",
            "What is the Carnot cycle efficiency limit?",
            "How does electromagnetic induction work?",
            "What is the Schrodinger equation?",
            "How were gravitational waves detected?",
            "What is the photoelectric effect?",
            "How does simple harmonic motion work?",
            "What is blackbody radiation?",
            "How do capacitors store energy?",
            "What is conservation of angular momentum?",
            "How does Bernoulli's equation relate pressure and velocity?",
            "What is wave-particle duality?",
            "How does thermal conductivity vary between materials?",
            "What is the Pauli exclusion principle?",
            "How does the ideal gas law work?",
            "What is quantum entanglement?",
            "How do magnetic fields affect moving charges?",
            "What is wave interference?",
            "How do heat engines convert thermal energy?",
            "What determines the speed of sound?",
            "What is centripetal acceleration?",
            "How do superconductors work?",
            "What is Archimedes' principle of buoyancy?",
            "What is the strong nuclear force?",
            "How does polarization of light work?",
            "What is Gauss's law for electric fields?",
            "What is Hubble's law about the expanding universe?",
            "How does nuclear fission release energy?",
            "What is the energy-time uncertainty principle?",
            "How does laser light work?",
            "What is friction and how does it work?",
            "What is the cosmic microwave background?",
            "How does resonance amplify vibrations?",
            "What is de Broglie wavelength?",
            "How do Kirchhoff's circuit laws work?",
        ],
        "cooking": [
            "What is the proper technique for sauteing?",
            "How does braising make tough cuts tender?",
            "What is mise en place and why is it important?",
            "What is the Maillard reaction?",
            "How do you maintain a sourdough starter?",
            "What is the proper way to sharpen a knife?",
            "How do you make a bechamel sauce?",
            "What is sous vide cooking?",
            "How does emulsification work in mayonnaise?",
            "What is caramelization?",
            "How do you ferment kimchi?",
            "What is the claw grip for knife safety?",
            "How does deglazing create pan sauces?",
            "What is blanching and what does it do?",
            "How does gluten develop in bread dough?",
            "Why are acids important in cooking?",
            "How does smoking preserve and flavor food?",
            "What is tempering chocolate?",
            "How do you make stock from bones?",
            "What is dry brining?",
            "How do you make a roux for thickening?",
            "What is confit cooking?",
            "How does pickling preserve food?",
            "What is wok hei?",
            "How does pasta water improve sauces?",
            "What is miso paste used for?",
            "How does laminated dough create layers?",
            "What are the five basic tastes?",
            "How do you render fat from meat?",
            "What is compound butter?",
            "How do you toast spices properly?",
            "What is ceviche and how does it work?",
            "Why is resting meat after cooking important?",
            "How do pasta shapes match with sauces?",
            "What is the purpose of brining poultry?",
            "How does gelatin set liquids?",
            "What is clarified butter (ghee)?",
            "How do smoke points affect oil selection?",
            "What is lacto-fermentation?",
            "How does deep frying create a crispy exterior?",
            "What is blind baking a pie crust?",
            "How do umami ingredients intensify flavor?",
            "What is the difference between broth and stock?",
            "How does cold fermentation improve bread?",
            "What are the different flour types for baking?",
            "How do fruit woods affect smoked meat flavor?",
            "What is the best temperature for roasting vegetables?",
            "How does buttermilk tenderize chicken?",
            "What is choux pastry?",
            "How do knife cuts affect cooking?",
        ],
        "music": [
            "What is the major scale pattern?",
            "How is a guitar tuned in standard tuning?",
            "What does a compressor do in audio?",
            "How do you start mixing a song?",
            "What is the pentatonic scale?",
            "How are seventh chords constructed?",
            "What do time signatures indicate?",
            "What defines electronic music genres?",
            "What are musical intervals?",
            "How does piano pedaling work?",
            "What is equalization (EQ) in audio?",
            "How does the circle of fifths organize keys?",
            "What is polyrhythm?",
            "How does MIDI transmit musical data?",
            "What types of reverb effects exist?",
            "What is the blues scale?",
            "How do chord inversions work?",
            "What is sidechain compression?",
            "What are musical modes?",
            "How is a basic drum pattern structured?",
            "What is parallel compression?",
            "How does the harmonic series affect timbre?",
            "What is typical song structure?",
            "How do synthesizer oscillators generate sound?",
            "How does stereo panning work in mixing?",
            "What are relative minor keys?",
            "What is a guitar capo used for?",
            "How do delay effects work?",
            "What is counterpoint in music?",
            "How do microphone polar patterns differ?",
            "What is tritone substitution in jazz?",
            "What is the mastering process?",
            "How do barre chords work on guitar?",
            "What is MIDI quantization?",
            "How does the Nashville number system work?",
            "What is gain staging in audio?",
            "How does vibrato add expressiveness?",
            "What are arpeggios?",
            "How does the dominant seventh resolve?",
            "How do you layer sounds in production?",
            "What is jazz improvisation over chord changes?",
            "How do audio buses simplify mixing?",
            "What is swing rhythm?",
            "What are secondary dominants?",
            "How does acoustic treatment improve a room?",
            "What is the loudness war?",
            "What are grace notes?",
            "What is the Nyquist sampling theorem?",
            "What is modal interchange?",
            "How does mid-side processing work?",
        ],
        "finance": [
            "How do stock exchanges match orders?",
            "What is modern portfolio theory?",
            "How is Value at Risk calculated?",
            "What are call options?",
            "Why do bond prices move inversely to rates?",
            "What is discounted cash flow valuation?",
            "How does double-entry bookkeeping work?",
            "What is the P/E ratio?",
            "How does compound interest grow?",
            "What are put options used for?",
            "What does a yield curve show?",
            "What is free cash flow?",
            "How do hedge funds generate returns?",
            "What does beta measure in finance?",
            "What is tax-loss harvesting?",
            "How does the Black-Scholes model work?",
            "What is the Sharpe ratio?",
            "How do central banks set monetary policy?",
            "What is dollar-cost averaging?",
            "How do credit default swaps work?",
            "What is operating leverage?",
            "What does EBITDA represent?",
            "How do market makers provide liquidity?",
            "What are convertible bonds?",
            "What is internal rate of return?",
            "What are Basel III capital requirements?",
            "How does the dividend discount model work?",
            "What is volatility skew in options?",
            "What is the Modigliani-Miller theorem?",
            "How do futures contracts work?",
            "What is working capital?",
            "How does CAPM estimate expected return?",
            "What does Sarbanes-Oxley require?",
            "How does Monte Carlo simulation apply to finance?",
            "What is WACC?",
            "How does arbitrage work?",
            "What is accounts receivable turnover?",
            "Why do index funds outperform active managers?",
            "What is preferred stock?",
            "What is the efficient market hypothesis?",
            "What do option Greeks measure?",
            "What is a leveraged buyout?",
            "How does amortization differ from depreciation?",
            "What are behavioral finance biases?",
            "What are real options in capital budgeting?",
            "What are sovereign bonds?",
            "How do structured products work?",
            "What is return on equity?",
            "How does venture capital work?",
            "What is accrual versus cash accounting?",
        ],
        "medicine": [
            "What are the four chambers of the heart?",
            "What is pharmacokinetics (ADME)?",
            "What does a complete blood count measure?",
            "How does laparoscopic surgery work?",
            "What is atherosclerosis?",
            "How does the immune system fight infection?",
            "What is the blood-brain barrier?",
            "How do antibiotics target bacteria?",
            "How does MRI imaging work?",
            "What are the symptoms of appendicitis?",
            "What do T cells do in the immune system?",
            "What is multiple sclerosis?",
            "How does the heart's electrical system work?",
            "What are NSAIDs and how do they work?",
            "What does a chest X-ray show?",
            "What is Parkinson's disease?",
            "How is atrial fibrillation treated?",
            "What functions does the liver perform?",
            "What is type 2 diabetes?",
            "How do CT scans create images?",
            "What causes pneumonia?",
            "What are the different types of antibodies?",
            "What are the types of stroke?",
            "How does hemoglobin carry oxygen?",
            "How is kidney function measured?",
            "What is sepsis?",
            "How does warfarin work as an anticoagulant?",
            "What causes Alzheimer's disease?",
            "What is pulmonary embolism?",
            "How does insulin regulate blood glucose?",
            "What is the Glasgow Coma Scale?",
            "How is hypertension treated?",
            "What does the vagus nerve control?",
            "How does asthma affect the airways?",
            "How are bone fractures classified?",
            "What is the complement system?",
            "How is epilepsy treated?",
            "What is the renin-angiotensin system?",
            "What does a colonoscopy screen for?",
            "How do thyroid hormones affect metabolism?",
            "What role do platelets play in clotting?",
            "What is COPD?",
            "How do the cranial nerves function?",
            "What is anaphylaxis and how is it treated?",
            "What are common electrolyte imbalances?",
            "What is rheumatoid arthritis?",
            "What are the meninges?",
            "What is sickle cell disease?",
            "How is deep vein thrombosis diagnosed?",
            "How do proton pump inhibitors work?",
        ],
    }


# ---------------------------------------------------------------------------
# Bridge query definitions
# ---------------------------------------------------------------------------

BRIDGE_QUERIES = [
    ("python", "medicine", "How is Python used in bioinformatics and medical research?"),
    ("python", "medicine", "What Python libraries process medical imaging data?"),
    ("ml", "medicine", "How can machine learning improve medical diagnosis?"),
    ("ml", "medicine", "How do neural networks detect diseases from medical images?"),
    ("ml", "medicine", "How is deep learning used in drug discovery?"),
    ("python", "ml", "How is PyTorch used for deep learning in Python?"),
    ("python", "ml", "What role does scikit-learn play in machine learning?"),
    ("finance", "physics", "How does physics apply to quantitative finance?"),
    ("finance", "physics", "What is Brownian motion in stock price modeling?"),
    ("finance", "ml", "How does machine learning detect financial fraud?"),
    ("finance", "ml", "How is reinforcement learning used in trading?"),
    ("sysadmin", "ml", "How do you manage GPU clusters for ML training?"),
    ("cooking", "physics", "What physics principles explain sous vide cooking?"),
    ("music", "physics", "How do frequency ratios create musical intervals?"),
    ("music", "ml", "How do neural networks generate music?"),
    ("medicine", "physics", "How does radiation therapy use physics to treat cancer?"),
    ("sysadmin", "medicine", "What is HIPAA-compliant network architecture?"),
    ("python", "finance", "What Python libraries are used in quantitative finance?"),
    ("cooking", "medicine", "How does food preparation affect nutrient absorption?"),
    ("music", "medicine", "How does music therapy help neurological recovery?"),
]

# ---------------------------------------------------------------------------
# Adversarial triplet definitions
# ---------------------------------------------------------------------------

ADVERSARIAL_TRIPLET_TEMPLATES = [
    # (query, positive_topic, positive_text, negative_topic, negative_text)
    ("How to tune the learning rate for neural networks", "ml", "Adjust the learning rate using warmup and cosine decay schedules. Start with 1e-3 for Adam and validate on held-out data.", "music", "Learning guitar requires tuning strings to the correct pitch rate. Practice at a steady rate of 30 minutes daily for consistent improvement."),
    ("What is a kernel in computing?", "sysadmin", "The Linux kernel manages hardware resources, process scheduling, and system calls. Kernel modules extend functionality without rebooting.", "cooking", "Popcorn kernels heat until internal moisture turns to steam. The kernel shell resists pressure until it explodes into a fluffy puff."),
    ("How does pooling reduce dimensions?", "ml", "Max pooling takes the largest value in a local region, reducing spatial dimensions while retaining the strongest activations in each feature map.", "cooking", "Pooling ingredients together in a large pot allows flavors to develop. Reduce the liquid by simmering until the sauce reaches desired thickness."),
    ("What is the purpose of a batch?", "ml", "A training batch is a subset of data processed together in one forward pass. Batch size affects gradient noise, memory usage, and convergence speed.", "cooking", "A batch of cookies requires precise measurements. Mix dry ingredients in one batch and wet in another before combining."),
    ("How do layers build features?", "ml", "Neural network layers build increasingly abstract features. Early layers detect edges, middle layers combine them into textures, and deep layers recognize objects.", "cooking", "Layering flavors builds depth in a dish. Start with aromatics, add spices, build with stock, and finish with fresh herbs and acid."),
    ("What is the role of channels?", "ml", "Input channels in a CNN correspond to features like RGB color channels. Convolutional filters learn combinations across channels to detect patterns.", "music", "Audio channels carry separate signals in a mix. Stereo uses left and right channels. Surround sound adds center, rear, and subwoofer channels."),
    ("How does attention focus on important parts?", "ml", "Self-attention computes compatibility scores between all positions. High attention weights focus the model on relevant tokens in the sequence.", "medicine", "Attention deficit disorders affect the brain's ability to focus. Stimulant medications increase dopamine, improving sustained attention."),
    ("What is the purpose of a pipeline?", "sysadmin", "CI/CD pipelines automate building, testing, and deploying code. Each stage runs in sequence, and failures block deployment.", "cooking", "A kitchen pipeline organizes prep in stages. First wash and chop vegetables, then mix sauces, then assemble and cook in order."),
    ("How do you handle overflow?", "sysadmin", "Buffer overflow occurs when data exceeds allocated memory. Stack canaries, ASLR, and bounds checking prevent exploitation.", "cooking", "Prevent pot overflow by reducing heat and leaving headspace. Starchy pasta water foams and overflows if the pot is too full."),
    ("What is a cluster?", "sysadmin", "A server cluster groups multiple machines to provide high availability and load balancing. Kubernetes manages container clusters across nodes.", "cooking", "Cluster tomatoes grow in bunches on the vine. They are sweeter than beefsteak varieties and ideal for roasting."),
    ("How does a fork work?", "sysadmin", "The fork() system call creates a child process that is a copy of the parent. The child gets its own memory space. Use exec() to run a different program in the child.", "cooking", "A fork is essential for testing doneness. Pierce meat with a fork to check tenderness. Cake is done when a fork inserted in the center comes out clean."),
    ("What is a bridge in networking?", "sysadmin", "A network bridge connects two Layer 2 segments into a single broadcast domain. Linux bridges connect virtual interfaces for container networking.", "music", "The bridge section of a song provides contrast between the second chorus and final chorus. It introduces new melody or harmony to maintain interest."),
    ("How does decay affect performance?", "ml", "Weight decay penalizes large parameter values, preventing overfitting. It acts as L2 regularization. Learning rate decay reduces the step size during training.", "music", "Reverb decay time controls how long sound reflections linger. Short decay sounds dry and tight. Long decay creates a spacious cathedral effect."),
    ("What is the purpose of a key?", "sysadmin", "SSH keys authenticate users without passwords. The private key stays on the client, and the public key is placed on the server. Ed25519 is the recommended algorithm.", "music", "The key of a song determines which notes and chords are used. C major uses all white piano keys. Modulating to a new key shifts the tonal center."),
    ("How do you balance a system?", "sysadmin", "Load balancing distributes traffic across multiple servers to prevent overload. Algorithms include round-robin, least connections, and weighted routing.", "cooking", "Balancing flavors means adjusting salt, acid, fat, and sweetness until no single taste dominates. Taste and adjust throughout cooking."),
    ("What is a chain?", "sysadmin", "IPtables chains are ordered lists of rules that filter network packets. The INPUT chain handles incoming packets. Rules are evaluated top-to-bottom with first match wins.", "finance", "A supply chain traces the flow of goods from raw materials to the consumer. Chain disruptions cause price increases and shortages."),
    ("How do transformers convert input?", "ml", "Transformer models convert input tokens to embeddings, then apply self-attention and feed-forward layers to produce contextual representations.", "physics", "Electrical transformers convert voltage levels using electromagnetic induction. A step-up transformer increases voltage. The ratio depends on the number of coil turns."),
    ("What is the role of momentum?", "ml", "Momentum in SGD accelerates gradients in consistent directions and dampens oscillations. It adds a fraction of the previous update to the current step.", "physics", "Momentum is the product of mass and velocity (p = mv). Conservation of momentum governs collisions. Impulse equals the change in momentum."),
    ("How does normalization improve results?", "ml", "Batch normalization standardizes layer activations to zero mean and unit variance. This stabilizes training, allows higher learning rates, and acts as mild regularization.", "cooking", "Normalizing dough temperature ensures consistent fermentation. Cold dough rises slowly. Warm dough rises fast. Target 75-78F for predictable bread timing."),
    ("What is regularization?", "ml", "Regularization techniques like dropout, weight decay, and data augmentation prevent neural networks from memorizing training data. They improve generalization to unseen examples.", "finance", "Financial regulation establishes rules for market participants. Regulators enforce disclosure, prevent fraud, and maintain systemic stability."),
    ("How do you optimize convergence?", "ml", "Learning rate warmup, gradient clipping, and adaptive optimizers like Adam help models converge reliably. Cosine scheduling smoothly reduces the learning rate over training.", "finance", "Currency convergence in the Eurozone required member states to align inflation rates, interest rates, and fiscal deficits before adopting the euro."),
    ("What causes instability in training?", "ml", "Exploding gradients cause loss spikes and NaN values. Learning rate too high, poor initialization, and numerical overflow are common causes. Gradient clipping and careful scheduling fix this.", "physics", "Nuclear instability occurs when the neutron-to-proton ratio falls outside the band of stability. Unstable nuclei undergo radioactive decay to reach a more stable configuration."),
    ("How do residual connections help?", "ml", "Skip connections in ResNet add the input to the layer output, creating a gradient shortcut. This prevents vanishing gradients and allows training of extremely deep networks.", "sysadmin", "Residual data on decommissioned drives poses a security risk. Secure wipe tools overwrite all sectors. Physical destruction is the most reliable method for sensitive data."),
    ("What is the purpose of masking?", "ml", "Attention masks prevent the model from attending to padding tokens or future positions. Causal masks enforce autoregressive generation by hiding tokens the model has not yet predicted.", "medicine", "Face masks reduce respiratory pathogen transmission by filtering droplets and aerosols. N95 respirators provide tighter filtration than surgical masks."),
    ("How do you evaluate model quality?", "ml", "Use held-out test sets, cross-validation, and domain-specific metrics like F1, BLEU, or mAP. Compare against baselines. Check calibration to ensure predicted probabilities are meaningful.", "cooking", "Evaluate dish quality by tasting for seasoning balance, checking texture, and assessing visual presentation. Temperature matters: hot food should arrive hot."),
    ("What is a node?", "sysadmin", "A Kubernetes node is a machine in the cluster that runs pods. Each node has a kubelet agent, container runtime, and kube-proxy. Nodes can be physical or virtual machines.", "music", "A node on a vibrating string is a point of zero displacement in a standing wave. Harmonics create nodes at integer fractions of the string length."),
    ("How does scaling affect performance?", "ml", "Neural scaling laws show loss decreases as a power law with model size, data, and compute. Larger models are more sample efficient but cost exponentially more to train.", "cooking", "Scaling a recipe requires adjusting ratios carefully. Doubling ingredients works for most items but leavening agents and spices need proportionally less."),
    ("What is a gradient?", "ml", "The gradient is the vector of partial derivatives of the loss with respect to each parameter. Backpropagation computes gradients efficiently. The optimizer uses them to update weights.", "physics", "A temperature gradient drives heat flow from hot to cold regions. Steeper gradients produce faster heat transfer. Fourier's law quantifies conduction along a temperature gradient."),
    ("How do embeddings represent meaning?", "ml", "Word embeddings map tokens to dense vectors where similar words are close. King minus man plus woman approximately equals queen. Contextual embeddings from transformers vary with surrounding words.", "finance", "Embedded options in bonds give the issuer or holder special rights. Callable bonds let the issuer redeem early. Puttable bonds let the holder sell back early."),
    ("What is the purpose of filtering?", "sysadmin", "Packet filtering inspects headers to allow or block traffic based on source, destination, port, and protocol. Stateful firewalls track connection state for smarter filtering.", "cooking", "Filtering stock through cheesecloth removes solids for a clear broth. Double-filter through a coffee filter for perfectly transparent consomme."),
    # Additional adversarial triplets to reach 200
    ("What is a loss function?", "ml", "Loss functions measure the difference between predictions and ground truth. Cross-entropy works for classification, MSE for regression. The choice affects how the model prioritizes different errors.", "finance", "A financial loss reduces a company's net income. Operating losses occur when expenses exceed revenue. Tax loss carryforwards offset future taxable income."),
    ("How does activation work?", "ml", "Activation functions introduce non-linearity between layers. ReLU outputs max(0, x). GELU and Swish are smoother alternatives. Without activation functions, stacked linear layers collapse to a single linear transform.", "medicine", "Immune cell activation occurs when a T cell receptor binds its specific antigen presented by an MHC molecule. Co-stimulatory signals are required to prevent anergy."),
    ("What is the role of precision?", "ml", "Precision measures the fraction of positive predictions that are actually correct. High precision means few false positives. It matters when false alarms are costly, like spam detection.", "cooking", "Precision in baking means exact measurements. Weigh ingredients on a digital scale for consistent results. Volume measurements with cups are less reliable."),
    ("How does pruning work?", "ml", "Network pruning removes weights or neurons with small magnitudes. Structured pruning removes entire channels for actual hardware speedup. The lottery ticket hypothesis suggests sparse subnetworks train well.", "cooking", "Pruning herb plants promotes bushy growth. Cut above a leaf node to encourage branching. Regular pruning keeps basil, rosemary, and thyme producing fresh leaves."),
    ("What is a model architecture?", "ml", "Model architecture defines the arrangement of layers, connections, and operations. ResNet uses skip connections. U-Net has encoder-decoder structure. Transformers use self-attention blocks.", "cooking", "The architecture of a wedding cake requires structural support. Dowels and boards between tiers prevent collapse. Stack from largest to smallest for stability."),
    ("How do you handle noise?", "ml", "Noisy labels can be handled with label smoothing, robust loss functions, or curriculum learning that starts with clean examples. Data cleaning and semi-supervised methods also help.", "music", "Noise in audio recordings comes from room reflections, electrical interference, and handling sounds. Noise gates mute signal below a threshold to clean quiet passages."),
    ("What is transfer in learning?", "ml", "Transfer learning reuses features from a model pre-trained on a large dataset. Freeze early layers and fine-tune later ones for the new task. This works even with limited labeled data.", "finance", "Wire transfers move funds electronically between banks. International transfers use SWIFT codes. Domestic transfers clear through the ACH network within 1-3 business days."),
    ("How does compression help?", "ml", "Model compression reduces size through quantization, pruning, and distillation. A compressed model runs faster on edge devices with minimal accuracy loss.", "music", "Audio compression reduces the dynamic range. Limiters, compressors, and multiband processors keep levels consistent. Over-compression removes musical dynamics."),
    ("What is a token?", "ml", "Tokens are the smallest units processed by language models. Tokenizers like BPE split words into subword pieces. Common words are single tokens. Rare words are broken into multiple tokens.", "finance", "Security tokens are digital representations of ownership on a blockchain. They represent equity, debt, or real assets. Regulatory compliance distinguishes security tokens from utility tokens."),
    ("How do you prevent overfitting?", "ml", "Overfitting occurs when a model memorizes training data. Prevent it with dropout, weight decay, data augmentation, early stopping, and using more training data.", "cooking", "Prevent over-fitting lids by leaving a small gap for steam. Pressure cookers seal tightly and require pressure release. Loose-fitting lids allow evaporation for reduction."),
]


# ---------------------------------------------------------------------------
# Generation logic
# ---------------------------------------------------------------------------

def generate_memories(rng: random.Random) -> list[dict[str, Any]]:
    """Generate all 5000 topic memories and 50 bridge memories."""
    topic_memory_pools = {
        "python": PYTHON_MEMORIES,
        "ml": ML_MEMORIES,
        "sysadmin": SYSADMIN_MEMORIES,
        "physics": PHYSICS_MEMORIES,
        "cooking": COOKING_MEMORIES,
        "music": MUSIC_MEMORIES,
        "finance": FINANCE_MEMORIES,
        "medicine": MEDICINE_MEMORIES,
    }

    memories: list[dict[str, Any]] = []
    mem_id = 0

    for topic, pool in topic_memory_pools.items():
        # We have ~65+ unique memories per topic, and need 625.
        # Cycle through the pool with slight variations to reach 625.
        subtopics = TOPIC_META[topic]["subtopics"]
        for i in range(MEMORIES_PER_TOPIC):
            base_text = pool[i % len(pool)]
            # Add subtle variation for cycles beyond the first
            cycle = i // len(pool)
            if cycle > 0:
                # Add contextual framing to create distinct variants
                prefixes = [
                    "In practice, ",
                    "It is important to note that ",
                    "A common pattern: ",
                    "For production systems, ",
                    "When working with large codebases, ",
                    "An experienced developer knows that ",
                    "A key insight: ",
                    "In real-world applications, ",
                    "For beginners: ",
                    "Advanced usage: ",
                    "Consider that ",
                    "Worth remembering: ",
                ]
                prefix = prefixes[cycle % len(prefixes)]
                text = prefix + base_text[0].lower() + base_text[1:]
            else:
                text = base_text

            subtopic = subtopics[i % len(subtopics)]
            memories.append({
                "id": mem_id,
                "text": text,
                "topic": topic,
                "tags": [topic, subtopic],
                "is_bridge": False,
            })
            mem_id += 1

    # Bridge memories
    for topic_a, topic_b, text in BRIDGE_MEMORIES:
        memories.append({
            "id": mem_id,
            "text": text,
            "topic": f"{topic_a}+{topic_b}",
            "tags": [topic_a, topic_b, "bridge"],
            "is_bridge": True,
        })
        mem_id += 1

    rng.shuffle(memories)
    # Re-assign IDs after shuffle for clean ordering
    for i, mem in enumerate(memories):
        mem["id"] = i

    return memories


def _find_relevant_ids(
    query_text: str,
    topic: str,
    memories: list[dict[str, Any]],
    rng: random.Random,
    count_range: tuple[int, int] = (3, 8),
) -> list[int]:
    """Find relevant memory IDs for a query by matching topic and keywords."""
    topic_memories = [m for m in memories if m["topic"] == topic and not m["is_bridge"]]
    # Simple keyword overlap scoring
    query_words = set(query_text.lower().split())
    scored = []
    for mem in topic_memories:
        mem_words = set(mem["text"].lower().split())
        overlap = len(query_words & mem_words)
        scored.append((overlap, mem["id"]))
    scored.sort(key=lambda x: -x[0])

    count = rng.randint(*count_range)
    # Take top scoring plus some random ones from top 20
    top_candidates = scored[:20]
    selected = [s[1] for s in top_candidates[:count]]
    # If not enough from keyword matching, pad with random from topic
    if len(selected) < count_range[0]:
        extra = rng.sample(
            [m["id"] for m in topic_memories if m["id"] not in selected],
            min(count_range[0] - len(selected), len(topic_memories)),
        )
        selected.extend(extra)
    return selected[:count]


def _find_bridge_relevant_ids(
    topic_a: str,
    topic_b: str,
    memories: list[dict[str, Any]],
    rng: random.Random,
) -> list[int]:
    """Find relevant IDs for a bridge query spanning two topics."""
    bridge_tag = f"{topic_a}+{topic_b}"
    bridge_tag_rev = f"{topic_b}+{topic_a}"
    bridge_mems = [
        m["id"] for m in memories
        if m["is_bridge"] and m["topic"] in (bridge_tag, bridge_tag_rev)
    ]
    # Also include some from each individual topic
    topic_a_mems = [m["id"] for m in memories if m["topic"] == topic_a and not m["is_bridge"]]
    topic_b_mems = [m["id"] for m in memories if m["topic"] == topic_b and not m["is_bridge"]]

    selected = list(bridge_mems)
    if topic_a_mems:
        selected.extend(rng.sample(topic_a_mems, min(2, len(topic_a_mems))))
    if topic_b_mems:
        selected.extend(rng.sample(topic_b_mems, min(2, len(topic_b_mems))))
    return selected


def generate_queries(
    memories: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate 400 topic queries + 20 bridge queries with ground truth."""
    topic_queries_map = _build_topic_queries()
    queries: list[dict[str, Any]] = []

    for topic, q_list in topic_queries_map.items():
        for q_text in q_list:
            relevant = _find_relevant_ids(q_text, topic, memories, rng)
            queries.append({
                "text": q_text,
                "topic": topic,
                "relevant_ids": relevant,
                "is_bridge": False,
            })

    for topic_a, topic_b, q_text in BRIDGE_QUERIES:
        relevant = _find_bridge_relevant_ids(topic_a, topic_b, memories, rng)
        queries.append({
            "text": q_text,
            "topic": f"{topic_a}+{topic_b}",
            "relevant_ids": relevant,
            "is_bridge": True,
        })

    return queries


def generate_triplets(
    memories: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate 200 adversarial triplets for metric training."""
    triplets: list[dict[str, Any]] = []
    mem_by_topic: dict[str, list[dict[str, Any]]] = {}
    for m in memories:
        t = m["topic"]
        if t not in mem_by_topic:
            mem_by_topic[t] = []
        mem_by_topic[t].append(m)

    # Use the handcrafted templates first (they have better adversarial quality)
    for query_text, pos_topic, pos_text, neg_topic, neg_text in ADVERSARIAL_TRIPLET_TEMPLATES:
        # Find the closest matching memory for positive
        pos_mems = mem_by_topic.get(pos_topic, [])
        neg_mems = mem_by_topic.get(neg_topic, [])
        if not pos_mems or not neg_mems:
            continue

        pos_words = set(pos_text.lower().split())
        best_pos = max(pos_mems, key=lambda m: len(set(m["text"].lower().split()) & pos_words))

        neg_words = set(neg_text.lower().split())
        best_neg = max(neg_mems, key=lambda m: len(set(m["text"].lower().split()) & neg_words))

        triplets.append({
            "query": query_text,
            "positive_id": best_pos["id"],
            "negative_id": best_neg["id"],
        })

    # Generate additional triplets to reach 200
    topics = list(TOPIC_META.keys())
    while len(triplets) < NUM_ADVERSARIAL_TRIPLETS:
        pos_topic = rng.choice(topics)
        neg_topic = rng.choice([t for t in topics if t != pos_topic])
        pos_mems = mem_by_topic.get(pos_topic, [])
        neg_mems = mem_by_topic.get(neg_topic, [])
        if not pos_mems or not neg_mems:
            continue

        pos_mem = rng.choice(pos_mems)
        # Find a negative that shares some words with the positive (lexically similar)
        pos_words = set(pos_mem["text"].lower().split())
        scored_negs = [
            (len(set(m["text"].lower().split()) & pos_words), m)
            for m in neg_mems
        ]
        scored_negs.sort(key=lambda x: -x[0])
        neg_mem = scored_negs[0][1] if scored_negs else rng.choice(neg_mems)

        # Use a portion of the positive text as the query
        pos_sentences = pos_mem["text"].split(". ")
        query = pos_sentences[0].rstrip(".") + "?"

        triplets.append({
            "query": query,
            "positive_id": pos_mem["id"],
            "negative_id": neg_mem["id"],
        })

    return triplets[:NUM_ADVERSARIAL_TRIPLETS]


def main() -> None:
    """Generate all benchmark data and save to data/ directory."""
    print("GENERATING SYNTHETIC BENCHMARK DATA")
    print("=" * 50)

    rng = random.Random(SEED)

    # Generate memories
    print("\nGenerating memories...")
    memories = generate_memories(rng)
    topic_counts: dict[str, int] = {}
    bridge_count = 0
    for m in memories:
        if m["is_bridge"]:
            bridge_count += 1
        else:
            topic_counts[m["topic"]] = topic_counts.get(m["topic"], 0) + 1
    print(f"  Total memories: {len(memories)}")
    print(f"  Bridge memories: {bridge_count}")
    for topic in sorted(topic_counts):
        print(f"  {topic}: {topic_counts[topic]}")

    # Generate queries
    print("\nGenerating queries...")
    queries = generate_queries(memories, rng)
    topic_query_counts: dict[str, int] = {}
    bridge_query_count = 0
    for q in queries:
        if q["is_bridge"]:
            bridge_query_count += 1
        else:
            topic_query_counts[q["topic"]] = topic_query_counts.get(q["topic"], 0) + 1
    print(f"  Total queries: {len(queries)}")
    print(f"  Bridge queries: {bridge_query_count}")
    for topic in sorted(topic_query_counts):
        print(f"  {topic}: {topic_query_counts[topic]}")

    avg_relevant = sum(len(q["relevant_ids"]) for q in queries) / len(queries)
    print(f"  Average relevant IDs per query: {avg_relevant:.1f}")

    # Generate triplets
    print("\nGenerating adversarial triplets...")
    triplets = generate_triplets(memories, rng)
    print(f"  Total triplets: {len(triplets)}")

    # Save everything
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    memories_path = DATA_DIR / "memories.json"
    with open(memories_path, "w") as f:
        json.dump(memories, f, indent=2)
    print(f"\nSaved {len(memories)} memories to {memories_path}")

    queries_path = DATA_DIR / "queries.json"
    with open(queries_path, "w") as f:
        json.dump(queries, f, indent=2)
    print(f"Saved {len(queries)} queries to {queries_path}")

    triplets_path = DATA_DIR / "triplets.json"
    with open(triplets_path, "w") as f:
        json.dump(triplets, f, indent=2)
    print(f"Saved {len(triplets)} triplets to {triplets_path}")

    topics_path = DATA_DIR / "topics.json"
    with open(topics_path, "w") as f:
        json.dump(TOPIC_META, f, indent=2)
    print(f"Saved {len(TOPIC_META)} topic definitions to {topics_path}")

    print("\n" + "=" * 50)
    print("GENERATION COMPLETE")
    print(f"  Memories: {len(memories)} ({bridge_count} bridge)")
    print(f"  Queries: {len(queries)} ({bridge_query_count} bridge)")
    print(f"  Triplets: {len(triplets)}")
    print(f"  Topics: {len(TOPIC_META)}")


if __name__ == "__main__":
    main()
