"""Functional v1 checkpointing APIs for zero_orbax.checkpoint.v1."""

from __future__ import annotations

from collections.abc import Mapping

from ml_switcheroo_types import Err

from zero_orbax._algebra import (
    JSON_METADATA_BYTES_CODEC,
    StoragePathDomainFault,
    raise_orbax_domain_error,
)
from zero_orbax._checkpoint.future_lib import Future
from zero_orbax._checkpoint.handlers_lib import (
    CompositeCheckpointHandler,
    PyTreeCheckpointHandler,
)
from zero_orbax.core import AtomicWrite, FileSystemIO
from zero_orbax.types import JsonValue, PathLike, PyTree, is_pytree_dict


def _prepare_v1_target_path(
    io: FileSystemIO,
    path: PathLike,
    *,
    overwrite: bool,
    operation: str,
) -> None:
    """Validate target directory overwrite policy before writing a v1 checkpoint.

    Args:
        io: Active ``FileSystemIO`` handler.
        path: Target checkpoint directory path.
        overwrite: Whether existing checkpoint contents may be overwritten.
        operation: Operation name recorded in domain error metadata.

    Raises:
        ValueError: If ``path`` exists and ``overwrite`` is ``False``.
    """
    if io.exists(path):
        if not overwrite:
            raise_orbax_domain_error(
                StoragePathDomainFault(
                    path=str(path),
                    operation=operation,
                    is_missing=False,
                    detail=f"Checkpoint path '{path}' already exists and overwrite=False.",
                )
            )
        io.remove(path)


def _write_v1_custom_metadata(
    path: PathLike,
    custom_metadata: Mapping[str, JsonValue] | None,
) -> None:
    """Persist optional v1 ``_custom_metadata.json`` via ``JSON_METADATA_BYTES_CODEC``.

    Args:
        path: Checkpoint directory path.
        custom_metadata: Optional custom metadata mapping to persist.
    """
    if custom_metadata is not None:
        meta_file = f"{str(path).rstrip('/')}/_custom_metadata.json"
        AtomicWrite().atomic_write_bytes(
            meta_file,
            JSON_METADATA_BYTES_CODEC.encode(dict(custom_metadata)),
        )


class v1:
    """Orbax Checkpoint v1 functional API namespace (`orbax.checkpoint.v1`)."""

    @staticmethod
    def save_pytree(
        path: PathLike,
        pytree: PyTree,
        *,
        overwrite: bool = False,
        custom_metadata: Mapping[str, JsonValue] | None = None,
    ) -> None:
        """Save a PyTree synchronously to ``path`` using the v1 functional interface.

        Args:
            path: Target checkpoint directory path.
            pytree: The PyTree structure to save.
            overwrite: Whether to overwrite ``path`` if it already exists. Defaults to False.
            custom_metadata: Optional custom metadata dictionary to store alongside the checkpoint. Defaults to None.

        Raises:
            ValueError: If ``path`` already exists and ``overwrite=False``.
        """
        io = FileSystemIO()
        _prepare_v1_target_path(io, path, overwrite=overwrite, operation="save_pytree")
        handler = PyTreeCheckpointHandler()
        handler.save(path, pytree)
        handler.finalize(path)
        _write_v1_custom_metadata(path, custom_metadata)

    @staticmethod
    def save_pytree_async(
        path: PathLike,
        pytree: PyTree,
        *,
        overwrite: bool = False,
        custom_metadata: Mapping[str, JsonValue] | None = None,
    ) -> Future:
        """Asynchronously save a PyTree to ``path`` and return a ``Future``.

        Args:
            path: Target checkpoint directory path.
            pytree: The PyTree structure to save.
            overwrite: Whether to overwrite ``path`` if it already exists. Defaults to False.
            custom_metadata: Optional custom metadata dictionary. Defaults to None.

        Returns:
            Future: Future representing the asynchronous save operation.

        Raises:
            ValueError: If ``path`` already exists and ``overwrite=False``.
        """
        io = FileSystemIO()
        _prepare_v1_target_path(io, path, overwrite=overwrite, operation="save_pytree_async")
        handler = PyTreeCheckpointHandler()
        sub_futures = handler.async_save(path, pytree) or []

        def _commit() -> None:
            """Finalize all PyTree handler futures and write custom metadata."""
            for sf in sub_futures:
                sf.result()
            _write_v1_custom_metadata(path, custom_metadata)

        return Future(result=None, commit_callback=_commit)

    @staticmethod
    def load_pytree(
        path: PathLike,
        abstract_pytree: PyTree = None,
    ) -> PyTree:
        """Load a PyTree from ``path`` using the v1 functional interface.

        Args:
            path: Source checkpoint directory path.
            abstract_pytree: Optional target template guiding container and array restoration. Defaults to None.

        Returns:
            PyTree: Restored PyTree structure.
        """
        return PyTreeCheckpointHandler().restore(path, item=abstract_pytree)

    @staticmethod
    def save_checkpointables(
        path: PathLike,
        checkpointables: Mapping[str, PyTree],
        *,
        overwrite: bool = False,
        custom_metadata: Mapping[str, JsonValue] | None = None,
    ) -> None:
        """Save a dictionary of named checkpointable items to ``path``.

        Args:
            path: Target checkpoint directory path.
            checkpointables: Mapping of item names to checkpointable objects.
            overwrite: Whether to overwrite ``path`` if it already exists. Defaults to False.
            custom_metadata: Optional custom metadata dictionary. Defaults to None.

        Raises:
            ValueError: If ``path`` already exists and ``overwrite=False``.
        """
        io = FileSystemIO()
        _prepare_v1_target_path(io, path, overwrite=overwrite, operation="save_checkpointables")
        comp_handler = CompositeCheckpointHandler(*checkpointables.keys())
        comp_handler.save(path, dict(checkpointables))
        comp_handler.finalize(path)
        _write_v1_custom_metadata(path, custom_metadata)

    @staticmethod
    def load_checkpointables(
        path: PathLike,
        abstract_checkpointables: Mapping[str, PyTree] | None = None,
    ) -> dict[str, PyTree]:
        """Load a dictionary of named checkpointable items from ``path``.

        Args:
            path: Source checkpoint directory path.
            abstract_checkpointables: Optional mapping of item names to target templates. Defaults to None.

        Returns:
            dict[str, PyTree]: Dictionary mapping item names to restored objects.
        """
        comp_handler = CompositeCheckpointHandler()
        restored = comp_handler.restore(path, item=abstract_checkpointables)
        return dict(restored) if is_pytree_dict(restored) else {}

    @staticmethod
    def custom_metadata(path: PathLike) -> dict[str, JsonValue] | None:
        """Read custom metadata persisted alongside a v1 checkpoint at ``path``.

        Args:
            path: Source checkpoint directory path.

        Returns:
            dict[str, JsonValue] | None: Custom metadata dictionary, or None if not present or invalid.
        """
        meta_file = f"{str(path).rstrip('/')}/_custom_metadata.json"
        raw = FileSystemIO().read(meta_file)
        if not raw:
            return None
        decoded = JSON_METADATA_BYTES_CODEC.decode(raw)
        if isinstance(decoded, Err):
            return None
        return decoded.value


save_pytree = v1.save_pytree
save_pytree_async = v1.save_pytree_async
load_pytree = v1.load_pytree
save_checkpointables = v1.save_checkpointables
load_checkpointables = v1.load_checkpointables

__all__ = [
    "load_checkpointables",
    "load_pytree",
    "save_checkpointables",
    "save_pytree",
    "save_pytree_async",
    "v1",
]
