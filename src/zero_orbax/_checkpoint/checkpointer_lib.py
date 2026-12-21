"""Checkpointers and checkpointer namespaces for zero_orbax.checkpoint."""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import TypeVar, overload

from ml_switcheroo_types import Err, Ok, Result
from zero_jax import numpy as jnp

from zero_orbax._algebra import (
    ShapeDTypeRestoreDomainFault,
    StoragePathDomainFault,
    ZeroOrbaxError,
)
from zero_orbax._checkpoint.args_lib import _CheckpointArgsBase, _unwrap_checkpoint_arg
from zero_orbax._checkpoint.future_lib import Future
from zero_orbax._checkpoint.handlers_lib import (
    AsyncCheckpointHandler,
    CheckpointHandler,
    PyTreeCheckpointHandler,
    StandardCheckpointHandler,
)
from zero_orbax.core import (
    AtomicityTemporaryPath,
    AtomicWrite,
    FileSystemIO,
    MsgpackEngine,
)
from zero_orbax.types import (
    AsyncOptions,
    AtomicityOptions,
    BarrierSyncFn,
    CheckpointMetadataStoreProtocol,
    FileOptions,
    FlaxGraphDefProtocol,
    JsonValue,
    MultiprocessingOptions,
    PathLike,
    PyTree,
    PyTreeMetadataOptions,
    TemporaryPathProtocol,
    normalize_path,
)

_ItemT = TypeVar("_ItemT", bound=PyTree)


def _validate_restored_against_template(
    restored: PyTree,
    template: PyTree,
    path_prefix: str = "$",
) -> Result[ZeroOrbaxError, None]:
    """Validate that ``restored`` matches ``template``'s container structure, leaf types, shapes, and dtypes.

    Args:
        restored: Restored PyTree node.
        template: Reference template PyTree node.
        path_prefix: Human-readable tree path for diagnostic fault reporting.

    Returns:
        Result[ZeroOrbaxError, None]: ``Ok(None)`` when valid, or ``Err(ShapeDTypeRestoreDomainFault)``.
    """
    if isinstance(template, Mapping):
        if not isinstance(restored, Mapping) or set(restored.keys()) != set(template.keys()):
            return Err(
                ShapeDTypeRestoreDomainFault(
                    expected_shape=None,
                    actual_shape=None,
                    expected_dtype=None,
                    actual_dtype=None,
                    detail=f"Mapping keys mismatch at {path_prefix}.",
                )
            )
        for key, tmpl_val in template.items():
            sub_res = _validate_restored_against_template(
                restored[key], tmpl_val, f"{path_prefix}.{key}"
            )
            if isinstance(sub_res, Err):
                return sub_res
        return Ok(None)
    if isinstance(template, (tuple, list)):
        if type(restored) is not type(template) or len(restored) != len(template):
            return Err(
                ShapeDTypeRestoreDomainFault(
                    expected_shape=None,
                    actual_shape=None,
                    expected_dtype=None,
                    actual_dtype=None,
                    detail=f"Sequence structure mismatch at {path_prefix}.",
                )
            )
        for idx, (r_val, t_val) in enumerate(zip(restored, template, strict=True)):
            sub_res = _validate_restored_against_template(r_val, t_val, f"{path_prefix}[{idx}]")
            if isinstance(sub_res, Err):
                return sub_res
        return Ok(None)
    if isinstance(template, jnp.ndarray):
        t_shape = tuple(int(d) for d in template.shape if isinstance(d, int))
        if not isinstance(restored, jnp.ndarray):
            return Err(
                ShapeDTypeRestoreDomainFault(
                    expected_shape=t_shape,
                    actual_shape=None,
                    expected_dtype=str(template.dtype),
                    actual_dtype=type(restored).__name__,
                    detail=f"Expected jnp.ndarray leaf at {path_prefix}.",
                )
            )
        r_shape = tuple(int(d) for d in restored.shape if isinstance(d, int))
        if r_shape != t_shape or str(restored.dtype) != str(template.dtype):
            return Err(
                ShapeDTypeRestoreDomainFault(
                    expected_shape=t_shape,
                    actual_shape=r_shape,
                    expected_dtype=str(template.dtype),
                    actual_dtype=str(restored.dtype),
                    detail=f"Array shape or dtype mismatch at {path_prefix}.",
                )
            )
        return Ok(None)
    if type(restored) is not type(template):
        return Err(
            ShapeDTypeRestoreDomainFault(
                expected_shape=None,
                actual_shape=None,
                expected_dtype=type(template).__name__,
                actual_dtype=type(restored).__name__,
                detail=f"Leaf type mismatch at {path_prefix}.",
            )
        )
    return Ok(None)


class AbstractCheckpointer:
    """Abstract base class for synchronous and asynchronous checkpointers."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize the AbstractCheckpointer.

        Args:
            *args: Optional positional initialization arguments.
            **kwargs: Optional keyword initialization arguments.
        """
        _ = (args, kwargs)
        self._closed = False

    def save(
        self,
        path: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Save an item to the specified path.

        Args:
            path: Destination path for the checkpoint.
            item: Item to save. Defaults to None.
            *pos_args: Additional positional save arguments.
            **kwargs: Additional keyword save arguments.

        Returns:
            Future | PyTree: Result of the save operation.

        Raises:
            NotImplementedError: Must be implemented by concrete subclasses.
        """
        raise NotImplementedError

    @overload
    def restore(
        self,
        directory: PathLike,
        item: FlaxGraphDefProtocol | _CheckpointArgsBase,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Overload for restoring given a ``FlaxGraphDefProtocol`` or ``CheckpointArgs`` wrapper.

        Args:
            directory: Source path to restore from.
            item: GraphDef or ``CheckpointArgs`` descriptor.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | PyTree: Restored item or ``Future``.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: _ItemT,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | _ItemT:
        """Overload for restoring into a typed template ``_ItemT``.

        Args:
            directory: Source path to restore from.
            item: Target structure to restore into.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | _ItemT: Restored item matching ``_ItemT`` or ``Future``.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: None = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Overload for restoring without a target template.

        Args:
            directory: Source path to restore from.
            item: ``None`` when restoring untyped checkpoint structure.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | PyTree: Restored PyTree or ``Future``.
        """

    def restore(
        self,
        directory: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Restore an item from the specified directory.

        Args:
            directory: Source path to restore from.
            item: Target structure to restore into. Defaults to None.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            PyTree: The restored item.

        Raises:
            NotImplementedError: Must be implemented by concrete subclasses.
        """
        raise NotImplementedError

    def metadata(self, path: PathLike | None = None) -> dict[str, JsonValue] | None:
        """Return checkpoint metadata for the specified path.

        Args:
            path: Checkpoint path. Defaults to None.

        Returns:
            dict[str, JsonValue] | None: Metadata dictionary, or ``None``.
        """
        return None

    def structure(self, path: PathLike | None = None) -> PyTree:
        """Return the structural tree of the checkpoint at ``path``.

        Args:
            path: Checkpoint path. Defaults to None.

        Returns:
            PyTree: Checkpoint structure, or ``None``.
        """
        return None

    def close(self) -> None:
        """Close the checkpointer and release resources."""
        self._closed = True

    def __enter__(self) -> AbstractCheckpointer:
        """Enter the runtime context for the checkpointer.

        Returns:
            AbstractCheckpointer: Self.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the runtime context and close the checkpointer.

        Args:
            exc_type: Exception type if raised.
            exc_val: Exception instance if raised.
            exc_tb: Exception traceback if raised.
        """
        self.close()


def _instantiate_temporary_path(
    temp_cls: type[TemporaryPathProtocol],
    path: PathLike,
    permission_mode: int | None = None,
) -> TemporaryPathProtocol:
    """Instantiate ``temp_cls`` with ``final_path=path`` or fall back to zero-arg construction.

    Args:
        temp_cls: ``TemporaryPathProtocol`` class to instantiate.
        path: Target destination path.
        permission_mode: Optional octal permission mode. Defaults to None.

    Returns:
        TemporaryPathProtocol: Instantiated temporary path object.
    """
    if issubclass(temp_cls, AtomicityTemporaryPath):
        return AtomicityTemporaryPath(final_path=path, permission_mode=permission_mode)
    return temp_cls()


class _BaseCheckpointerImpl(AbstractCheckpointer):
    """Shared handler, path, and metadata implementation for synchronous and asynchronous checkpointers."""

    def __init__(
        self,
        handler: CheckpointHandler | None = None,
        *,
        primary_host: int | None = 0,
        active_processes: set[int] | None = None,
        barrier_sync_fn: BarrierSyncFn | None = None,
        path_permission_mode: int | None = None,
        checkpoint_metadata_store: CheckpointMetadataStoreProtocol | None = None,
        temporary_path_cls: type[TemporaryPathProtocol] | None = None,
        multiprocessing_options: MultiprocessingOptions | None = None,
        file_options: FileOptions | None = None,
        atomicity_options: AtomicityOptions | None = None,
        temporary_path_class: type[TemporaryPathProtocol] | None = None,
    ) -> None:
        """Initialize shared checkpointer state.

        Args:
            handler: The ``CheckpointHandler`` used to save and restore items. Defaults to None.
            primary_host: Primary host index for multi-process metadata writes. Defaults to 0.
            active_processes: Optional set of active process indices. Defaults to None.
            barrier_sync_fn: Optional barrier synchronization callback. Defaults to None.
            path_permission_mode: Optional octal permission mode for created directories. Defaults to None.
            checkpoint_metadata_store: Optional metadata store implementation. Defaults to None.
            temporary_path_cls: Optional class used to manage temporary staging paths. Defaults to None.
            multiprocessing_options: Optional ``MultiprocessingOptions``. Defaults to None.
            file_options: Optional ``FileOptions``. Defaults to None.
            atomicity_options: Optional ``AtomicityOptions``. Defaults to None.
            temporary_path_class: Optional alias for ``temporary_path_cls``. Defaults to None.
        """
        super().__init__()
        self.handler = handler
        self.primary_host = primary_host
        self.active_processes = active_processes
        self.barrier_sync_fn = barrier_sync_fn
        self.path_permission_mode = path_permission_mode
        self.multiprocessing_options = multiprocessing_options or (
            MultiprocessingOptions(
                primary_host=primary_host,
                active_processes=active_processes,
            )
            if (primary_host != 0 or active_processes is not None)
            else None
        )
        self.file_options = file_options or (
            FileOptions(path_permission_mode=path_permission_mode)
            if path_permission_mode is not None
            else None
        )
        self.atomicity_options = atomicity_options
        self.checkpoint_metadata_store = checkpoint_metadata_store
        self.temporary_path_cls = (
            temporary_path_cls if temporary_path_cls is not None else temporary_path_class
        )
        self.temporary_path_class = self.temporary_path_cls

    def _save_sync(
        self,
        path: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> None:
        """Save ``item`` synchronously to ``path`` using the configured handler.

        Args:
            path: Destination path for the checkpoint.
            item: Item to save. Defaults to None.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.
        """
        perm_mode = (
            self.file_options.path_permission_mode if self.file_options is not None else None
        )
        temp_obj: TemporaryPathProtocol | None = None
        active_path: PathLike = path
        if self.temporary_path_class is not None:
            temp_obj = _instantiate_temporary_path(self.temporary_path_class, path, perm_mode)
            temp_obj.create()
            active_path = temp_obj.get()
        elif perm_mode is not None:
            FileSystemIO().makedirs(path, exist_ok=True, permission_mode=perm_mode)

        if self.handler is not None:
            self.handler.save(active_path, item, *pos_args, **kwargs)
            self.handler.finalize(active_path)
        else:
            payload = _unwrap_checkpoint_arg(item, kwargs)
            key = str(active_path).rstrip("/")
            AtomicWrite().atomic_write_bytes(
                f"{key}/checkpoint.msgpack",
                MsgpackEngine().packb(payload),
                permission_mode=perm_mode,
            )
        if temp_obj is not None:
            temp_obj.finalize()
        if self.barrier_sync_fn is not None:
            self.barrier_sync_fn(str(path), 300)
        if self.checkpoint_metadata_store is not None:
            self.checkpoint_metadata_store.write(path, {"path": str(path)})

    def _restore_sync(
        self,
        directory: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Restore an item synchronously from ``directory`` using the configured handler.

        Args:
            directory: Source path for the checkpoint.
            item: Optional target structure to restore into. Defaults to None.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: The restored item.
        """
        if self.handler is not None:
            return self.handler.restore(directory, item, *pos_args, **kwargs)
        key = str(directory).rstrip("/")
        raw = FileSystemIO().read(f"{key}/checkpoint.msgpack")
        if raw:
            return MsgpackEngine().unpackb(raw)
        return _unwrap_checkpoint_arg(item, kwargs)

    def metadata(self, path: PathLike | None = None) -> dict[str, JsonValue] | None:
        """Retrieve checkpoint metadata from the underlying handler or metadata store.

        Args:
            path: Checkpoint directory path. Defaults to None.

        Returns:
            dict[str, JsonValue] | None: Metadata dictionary, or ``None``.
        """
        if self.checkpoint_metadata_store is not None and path is not None:
            return self.checkpoint_metadata_store.read(path)
        if self.handler is not None:
            return self.handler.metadata(path)
        return None

    def structure(self, path: PathLike | None = None) -> PyTree:
        """Retrieve the structural skeleton of the checkpoint from the handler.

        Args:
            path: Checkpoint directory path. Defaults to None.

        Returns:
            PyTree: Structure of the checkpoint, or ``None``.
        """
        if self.handler is not None:
            return self.handler.structure(path)
        return None

    def create_temporary_path(self, path: PathLike | None = None) -> pathlib.Path | None:
        """Create a temporary staging path for atomic checkpoint writes.

        Args:
            path: Optional final destination path. Defaults to None.

        Returns:
            pathlib.Path | None: Temporary staging path if ``path`` is provided, otherwise ``None``.
        """
        if path is None:
            return None
        norm = normalize_path(path)
        return norm.parent / f"{norm.name}.orbax-checkpoint-tmp"

    def close(self) -> None:
        """Close the checkpointer and its underlying handler."""
        super().close()
        if self.handler is not None:
            self.handler.close()
        if self.checkpoint_metadata_store is not None:
            self.checkpoint_metadata_store.close()


class Checkpointer(_BaseCheckpointerImpl):
    """Synchronous checkpointer wrapping a ``CheckpointHandler``."""

    def __init__(
        self,
        handler: CheckpointHandler | None = None,
        *,
        primary_host: int | None = 0,
        active_processes: set[int] | None = None,
        barrier_sync_fn: BarrierSyncFn | None = None,
        path_permission_mode: int | None = None,
        checkpoint_metadata_store: CheckpointMetadataStoreProtocol | None = None,
        temporary_path_cls: type[TemporaryPathProtocol] | None = None,
        multiprocessing_options: MultiprocessingOptions | None = None,
        file_options: FileOptions | None = None,
        atomicity_options: AtomicityOptions | None = None,
        temporary_path_class: type[TemporaryPathProtocol] | None = None,
    ) -> None:
        """Initialize the synchronous Checkpointer.

        Args:
            handler: The ``CheckpointHandler`` used to save and restore items. Defaults to None.
            primary_host: Primary host index for multi-process metadata writes. Defaults to 0.
            active_processes: Optional set of active process indices. Defaults to None.
            barrier_sync_fn: Optional barrier synchronization callback. Defaults to None.
            path_permission_mode: Optional octal permission mode for created directories. Defaults to None.
            checkpoint_metadata_store: Optional metadata store implementation. Defaults to None.
            temporary_path_cls: Optional class used to manage temporary staging paths. Defaults to None.
            multiprocessing_options: Optional ``MultiprocessingOptions``. Defaults to None.
            file_options: Optional ``FileOptions``. Defaults to None.
            atomicity_options: Optional ``AtomicityOptions``. Defaults to None.
            temporary_path_class: Optional alias for ``temporary_path_cls``. Defaults to None.
        """
        super().__init__(
            handler=handler,
            primary_host=primary_host,
            active_processes=active_processes,
            barrier_sync_fn=barrier_sync_fn,
            path_permission_mode=path_permission_mode,
            checkpoint_metadata_store=checkpoint_metadata_store,
            temporary_path_cls=temporary_path_cls,
            multiprocessing_options=multiprocessing_options,
            file_options=file_options,
            atomicity_options=atomicity_options,
            temporary_path_class=temporary_path_class,
        )

    def save(
        self,
        path: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Save ``item`` synchronously to ``path`` using the configured handler.

        Args:
            path: Destination path for the checkpoint.
            item: Item to save. Defaults to None.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: Always returns ``None`` for synchronous ``Checkpointer``.
        """
        self._save_sync(path, item, *pos_args, **kwargs)
        return None

    @overload
    def restore(
        self,
        directory: PathLike,
        item: FlaxGraphDefProtocol | _CheckpointArgsBase,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Overload for synchronous restore given a ``FlaxGraphDefProtocol`` or ``CheckpointArgs`` wrapper.

        Args:
            directory: Source path for the checkpoint.
            item: GraphDef or ``CheckpointArgs`` descriptor.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: Restored PyTree or module.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: _ItemT,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> _ItemT:
        """Overload for synchronous restore preserving the exact static type ``_ItemT`` of ``item``.

        Args:
            directory: Source path for the checkpoint.
            item: Target structure template of type ``_ItemT``.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            _ItemT: Restored item matching ``_ItemT``.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: None = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Overload for synchronous restore without a target template.

        Args:
            directory: Source path for the checkpoint.
            item: ``None`` when restoring untyped checkpoint structure.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: The restored PyTree item.
        """

    def restore(
        self,
        directory: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Restore an item synchronously from ``directory`` using the configured handler.

        Args:
            directory: Source path for the checkpoint.
            item: Optional target structure to restore into. Defaults to None.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: The restored item.
        """
        return self._restore_sync(directory, item, *pos_args, **kwargs)


class AsyncCheckpointer(_BaseCheckpointerImpl):
    """Asynchronous checkpointer coordinating background saves and futures."""

    def __init__(
        self,
        handler: CheckpointHandler | None = None,
        timeout_secs: int = 300,
        *,
        _handler: CheckpointHandler | None = None,
        primary_host: int | None = 0,
        active_processes: set[int] | None = None,
        barrier_sync_fn: BarrierSyncFn | None = None,
        post_finalization_callback: Callable[[], None] | None = None,
        path_permission_mode: int | None = None,
        async_options: AsyncOptions | None = None,
        multiprocessing_options: MultiprocessingOptions | None = None,
        temporary_path_cls: type[TemporaryPathProtocol] | None = None,
        file_options: FileOptions | None = None,
        checkpoint_metadata_store: CheckpointMetadataStoreProtocol | None = None,
        atomicity_options: AtomicityOptions | None = None,
        temporary_path_class: type[TemporaryPathProtocol] | None = None,
    ) -> None:
        """Initialize the AsyncCheckpointer.

        Args:
            handler: ``CheckpointHandler`` instance for saving and restoring. Defaults to None.
            timeout_secs: Timeout in seconds for async operations. Defaults to 300.
            _handler: Optional alternate ``CheckpointHandler`` keyword parameter. Defaults to None.
            primary_host: Primary host index for multi-process metadata writes. Defaults to 0.
            active_processes: Optional set of active process indices. Defaults to None.
            barrier_sync_fn: Optional barrier synchronization callback. Defaults to None.
            post_finalization_callback: Optional callback invoked after async finalization. Defaults to None.
            path_permission_mode: Optional octal permission mode for created directories. Defaults to None.
            async_options: Optional ``AsyncOptions``. Defaults to None.
            multiprocessing_options: Optional ``MultiprocessingOptions``. Defaults to None.
            temporary_path_cls: Optional temporary path class. Defaults to None.
            file_options: Optional ``FileOptions``. Defaults to None.
            checkpoint_metadata_store: Optional metadata store implementation. Defaults to None.
            atomicity_options: Optional ``AtomicityOptions``. Defaults to None.
            temporary_path_class: Optional alias for ``temporary_path_cls``. Defaults to None.
        """
        resolved_handler = handler if handler is not None else _handler
        super().__init__(
            handler=resolved_handler,
            primary_host=primary_host,
            active_processes=active_processes,
            barrier_sync_fn=barrier_sync_fn,
            path_permission_mode=path_permission_mode,
            checkpoint_metadata_store=checkpoint_metadata_store,
            temporary_path_cls=temporary_path_cls,
            multiprocessing_options=multiprocessing_options,
            file_options=file_options,
            atomicity_options=atomicity_options,
            temporary_path_class=temporary_path_class,
        )
        self.async_options = async_options
        self.timeout_secs = (
            async_options.timeout_secs
            if (async_options is not None and timeout_secs == 300)
            else timeout_secs
        )
        self.post_finalization_callback = post_finalization_callback
        self._pending_futures: list[Future] = []

    def save(
        self,
        path: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future:
        """Initiate an asynchronous save operation and return a ``Future``.

        Args:
            path: Destination path for the checkpoint.
            item: Item to save. Defaults to None.
            *pos_args: Additional positional save arguments.
            **kwargs: Additional keyword save arguments.

        Returns:
            Future: Future representing the asynchronous save operation.
        """
        perm_mode = (
            self.file_options.path_permission_mode if self.file_options is not None else None
        )
        active_barrier = (
            self.async_options.barrier_sync_fn
            if (self.async_options is not None and self.async_options.barrier_sync_fn is not None)
            else self.barrier_sync_fn
        )
        if isinstance(self.handler, AsyncCheckpointHandler):
            temp_obj: TemporaryPathProtocol | None = None
            active_path: PathLike = path
            if self.temporary_path_class is not None:
                temp_obj = _instantiate_temporary_path(
                    self.temporary_path_class,
                    path,
                    perm_mode,
                )
                temp_obj.create()
                active_path = temp_obj.get()
            elif perm_mode is not None:
                FileSystemIO().makedirs(path, exist_ok=True, permission_mode=perm_mode)
            sub_futures = self.handler.async_save(active_path, item, *pos_args, **kwargs) or []

            def _commit() -> None:
                """Finalize all handler futures and run barrier/post-finalization hooks."""
                for sf in sub_futures:
                    sf.result(timeout=float(self.timeout_secs))
                if temp_obj is not None:
                    temp_obj.finalize()
                if active_barrier is not None:
                    active_barrier(str(path), self.timeout_secs)
                if self.checkpoint_metadata_store is not None:
                    self.checkpoint_metadata_store.write(path, {"path": str(path)})

            fut = Future(result=None, commit_callback=_commit)
        else:
            self._save_sync(path, item, *pos_args, **kwargs)

            def _sync_commit() -> None:
                """Run async_options barrier synchronization after synchronous handler save."""
                if (
                    self.async_options is not None
                    and self.async_options.barrier_sync_fn is not None
                ):
                    self.async_options.barrier_sync_fn(str(path), self.timeout_secs)

            fut = Future(result=None, commit_callback=_sync_commit)
        self._pending_futures.append(fut)
        return fut

    @overload
    def restore(
        self,
        directory: PathLike,
        item: FlaxGraphDefProtocol | _CheckpointArgsBase,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Overload for asynchronous restore given a ``FlaxGraphDefProtocol`` or ``CheckpointArgs`` wrapper.

        Args:
            directory: Source path for the checkpoint.
            item: GraphDef or ``CheckpointArgs`` descriptor.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | PyTree: Future wrapping the restored item.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: _ItemT,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | _ItemT:
        """Overload for asynchronous restore into target structure ``_ItemT``.

        Args:
            directory: Source path for the checkpoint.
            item: Target structure to restore into.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | _ItemT: Future wrapping the restored item.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: None = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Overload for asynchronous restore without a target template.

        Args:
            directory: Source path for the checkpoint.
            item: ``None`` when restoring untyped checkpoint structure.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | PyTree: Future wrapping the restored item.
        """

    def restore(
        self,
        directory: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> Future | PyTree:
        """Initiate an asynchronous restore operation and return a ``Future``.

        Args:
            directory: Source path for the checkpoint.
            item: Optional target structure to restore into. Defaults to None.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            Future | PyTree: Future wrapping the restored item.
        """
        restored = self._restore_sync(directory, item, *pos_args, **kwargs)
        fut = Future(result=restored)
        self._pending_futures.append(fut)
        return fut

    def check_for_errors(self) -> None:
        """Check whether any background save operations raised an error."""
        for fut in self._pending_futures:
            fut.result()

    def wait_until_finished(self) -> None:
        """Block until all pending asynchronous save operations have finalized."""
        for fut in self._pending_futures:
            fut.result()
        self._pending_futures.clear()
        active_post_cb = (
            self.async_options.post_finalization_callback
            if (
                self.async_options is not None
                and self.async_options.post_finalization_callback is not None
            )
            else self.post_finalization_callback
        )
        if active_post_cb is not None:
            active_post_cb()


class PyTreeCheckpointer(Checkpointer):
    """Convenience checkpointer pre-configured with a ``PyTreeCheckpointHandler``."""

    def __init__(
        self,
        primary_host: int | None = 0,
        use_ocdbt: bool = True,
        use_zarr3: bool = False,
        use_compression: bool = True,
    ) -> None:
        """Initialize the PyTreeCheckpointer.

        Args:
            primary_host: Primary host index for metadata writes. Defaults to 0.
            use_ocdbt: Whether to use OCDBT storage format. Defaults to True.
            use_zarr3: Whether to use Zarr v3 format. Defaults to False.
            use_compression: Whether to enable compression. Defaults to True.
        """
        mp_opts = MultiprocessingOptions(primary_host=primary_host)
        super().__init__(
            handler=PyTreeCheckpointHandler(
                use_ocdbt=use_ocdbt,
                use_zarr3=use_zarr3,
                use_compression=use_compression,
                multiprocessing_options=mp_opts,
            ),
            multiprocessing_options=mp_opts,
        )
        self.primary_host = primary_host
        self.use_ocdbt = use_ocdbt
        self.use_zarr3 = use_zarr3
        self.use_compression = use_compression

    @overload
    def restore(
        self,
        directory: PathLike,
        item: FlaxGraphDefProtocol | _CheckpointArgsBase,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Overload for synchronous PyTree restore given a ``FlaxGraphDefProtocol`` or ``CheckpointArgs`` wrapper.

        Args:
            directory: Source checkpoint directory path.
            item: GraphDef or ``CheckpointArgs`` descriptor.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: Restored PyTree or module.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: _ItemT,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> _ItemT:
        """Overload for synchronous PyTree restore preserving the exact static type ``_ItemT`` of ``item``.

        Args:
            directory: Source checkpoint directory path.
            item: Target PyTree template of type ``_ItemT``.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            _ItemT: Restored PyTree matching ``_ItemT``.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: None = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Overload for synchronous PyTree restore without a target template.

        Args:
            directory: Source checkpoint directory path.
            item: ``None`` when restoring untyped checkpoint structure.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: The restored PyTree item.
        """

    def restore(
        self,
        directory: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Restore a PyTree synchronously from ``directory``.

        Args:
            directory: Source checkpoint directory path.
            item: Optional target PyTree template. Defaults to None.
            *pos_args: Additional positional arguments forwarded to the handler.
            **kwargs: Additional keyword arguments forwarded to the handler.

        Returns:
            PyTree: The restored PyTree item.
        """
        return self._restore_sync(directory, item, *pos_args, **kwargs)

    def restore_typed(
        self,
        directory: PathLike,
        template: _ItemT,
    ) -> Result[ZeroOrbaxError, _ItemT]:
        """Restore a PyTree synchronously and validate its structure, leaf types, shapes, and dtypes against ``template``.

        Args:
            directory: Source checkpoint directory path.
            template: Target PyTree template specifying expected container structure, leaf types, shapes, and dtypes.

        Returns:
            Result[ZeroOrbaxError, _ItemT]: ``Ok(restored)`` matching ``_ItemT`` or ``Err(ZeroOrbaxError)``.
        """
        key = str(directory).rstrip("/")
        if not FileSystemIO().read(f"{key}/checkpoint.msgpack"):
            return Err(
                StoragePathDomainFault(
                    path=str(directory),
                    operation="restore_typed",
                    is_missing=True,
                    detail=f"Checkpoint artifact missing at {directory!r}.",
                )
            )
        restored: _ItemT = self.restore(directory, template)
        check_res = _validate_restored_against_template(restored, template)
        if isinstance(check_res, Err):
            return check_res
        return Ok(restored)


class StandardCheckpointer(AsyncCheckpointer):
    """Asynchronous checkpointer pre-configured with ``StandardCheckpointHandler``."""

    def __init__(
        self,
        primary_host: int | None = 0,
        *,
        async_options: AsyncOptions | None = None,
        multiprocessing_options: MultiprocessingOptions | None = None,
        file_options: FileOptions | None = None,
        atomicity_options: AtomicityOptions | None = None,
        checkpoint_metadata_store: CheckpointMetadataStoreProtocol | None = None,
        temporary_path_class: type[TemporaryPathProtocol] | None = None,
        save_concurrent_gb: int = 96,
        restore_concurrent_gb: int = 96,
        pytree_metadata_options: PyTreeMetadataOptions | None = None,
        use_ocdbt: bool = True,
        **kwargs: PyTree,
    ) -> None:
        """Initialize the StandardCheckpointer.

        Args:
            primary_host: Primary host index for metadata writes. Defaults to 0.
            async_options: Optional ``AsyncOptions``. Defaults to None.
            multiprocessing_options: Optional ``MultiprocessingOptions``. Defaults to None.
            file_options: Optional ``FileOptions``. Defaults to None.
            atomicity_options: Optional ``AtomicityOptions``. Defaults to None.
            checkpoint_metadata_store: Optional metadata store implementation. Defaults to None.
            temporary_path_class: Optional temporary path class. Defaults to None.
            save_concurrent_gb: Max concurrent GB during save. Defaults to 96.
            restore_concurrent_gb: Max concurrent GB during restore. Defaults to 96.
            pytree_metadata_options: Optional ``PyTreeMetadataOptions``. Defaults to None.
            use_ocdbt: Whether to use OCDBT storage format. Defaults to True.
            **kwargs: Additional keyword options for ``StandardCheckpointHandler``.
        """
        resolved_mp = multiprocessing_options or MultiprocessingOptions(primary_host=primary_host)
        super().__init__(
            handler=StandardCheckpointHandler(
                save_concurrent_gb=save_concurrent_gb,
                restore_concurrent_gb=restore_concurrent_gb,
                multiprocessing_options=resolved_mp,
                pytree_metadata_options=pytree_metadata_options,
                use_ocdbt=use_ocdbt,
            ),
            primary_host=primary_host,
            multiprocessing_options=resolved_mp,
            async_options=async_options,
            file_options=file_options,
            atomicity_options=atomicity_options,
            checkpoint_metadata_store=checkpoint_metadata_store,
            temporary_path_class=temporary_path_class,
        )
        self.extra_kwargs: dict[str, PyTree] = dict(kwargs)

    @overload
    def restore(
        self,
        directory: PathLike,
        item: FlaxGraphDefProtocol | _CheckpointArgsBase,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Overload for standard PyTree restore given a ``FlaxGraphDefProtocol`` or ``CheckpointArgs`` wrapper.

        Args:
            directory: Source checkpoint path.
            item: GraphDef or ``CheckpointArgs`` descriptor.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            PyTree: The restored PyTree or module.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: _ItemT,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> _ItemT:
        """Overload for standard PyTree restore preserving the exact static type ``_ItemT`` of ``item``.

        Args:
            directory: Source checkpoint path.
            item: Target PyTree template of type ``_ItemT``.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            _ItemT: Restored PyTree matching ``_ItemT``.
        """

    @overload
    def restore(
        self,
        directory: PathLike,
        item: None = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Overload for standard PyTree restore without a target template.

        Args:
            directory: Source checkpoint path.
            item: ``None`` when restoring untyped checkpoint structure.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            PyTree: The restored PyTree item.
        """

    def restore(
        self,
        directory: PathLike,
        item: PyTree = None,
        *pos_args: PyTree,
        **kwargs: PyTree,
    ) -> PyTree:
        """Restore a standard PyTree item from ``directory``.

        Args:
            directory: Source checkpoint path.
            item: Optional target PyTree template. Defaults to None.
            *pos_args: Additional positional restore arguments.
            **kwargs: Additional keyword restore arguments.

        Returns:
            PyTree: The restored PyTree item.
        """
        return self._restore_sync(directory, item, *pos_args, **kwargs)


class abstract_checkpointer:
    """Namespace exporting ``AbstractCheckpointer``."""

    AbstractCheckpointer = AbstractCheckpointer


class async_checkpointer:
    """Namespace exporting ``AsyncCheckpointer``."""

    AsyncCheckpointer = AsyncCheckpointer


class checkpointer:
    """Namespace exporting ``Checkpointer``."""

    Checkpointer = Checkpointer


class pytree_checkpointer:
    """Namespace exporting ``PyTreeCheckpointer``."""

    PyTreeCheckpointer = PyTreeCheckpointer


class standard_checkpointer:
    """Namespace exporting ``StandardCheckpointer``."""

    StandardCheckpointer = StandardCheckpointer


__all__ = [
    "AbstractCheckpointer",
    "AsyncCheckpointer",
    "Checkpointer",
    "PyTreeCheckpointer",
    "StandardCheckpointer",
    "_instantiate_temporary_path",
    "abstract_checkpointer",
    "async_checkpointer",
    "checkpointer",
    "pytree_checkpointer",
    "standard_checkpointer",
]
