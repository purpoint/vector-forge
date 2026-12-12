"""Export installed project dependency closure, excluding unrelated runner tools.

Run after installing .[ann,test] and before installing audit tooling. Preserve
resolved versions for the current Python/platform rather than re-resolving a
lock produced on a different interpreter. Requires packaging from the test extra.
"""

from importlib.metadata import distribution
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def resolved_requirements(root="vectorforge", extras=("ann", "test")):
    resolved = {}
    visited = set()

    def visit(name, active_extras=()):
        key = (canonicalize_name(name), frozenset(active_extras))
        if key in visited:
            return
        visited.add(key)
        package = distribution(name)
        canonical = canonicalize_name(package.metadata["Name"])
        if canonical != canonicalize_name(root):
            resolved[canonical] = package.version
        for raw in package.requires or []:
            requirement = Requirement(raw)
            if requirement.marker is None or any(
                requirement.marker.evaluate({"extra": extra})
                for extra in ("", *active_extras)
            ):
                visit(requirement.name, requirement.extras)

    visit(root, extras)
    if not resolved:
        raise RuntimeError("empty dependency graph; reinstall the project metadata")
    return [f"{name}=={version}" for name, version in sorted(resolved.items())]


if __name__ == "__main__":
    print("\n".join(resolved_requirements()))
