import { EventEmitter } from './EventEmitter';
import { EngineLogger } from './Logger';

export interface Command {
  readonly label: string;
  execute(): void;
  undo(): void;
}

interface CommandHistoryEvents {
  change: { canUndo: boolean; canRedo: boolean; undoLabel: string | null; redoLabel: string | null };
  [key: string]: unknown;
}

const MAX_HISTORY = 100;

export class CommandHistory extends EventEmitter<CommandHistoryEvents> {
  private undoStack: Command[] = [];
  private redoStack: Command[] = [];

  public get canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  public get canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  public get undoLabel(): string | null {
    return this.undoStack.length > 0 ? this.undoStack[this.undoStack.length - 1].label : null;
  }

  public get redoLabel(): string | null {
    return this.redoStack.length > 0 ? this.redoStack[this.redoStack.length - 1].label : null;
  }

  /**
   * Executes a command and records it on the undo stack.
   */
  public execute(command: Command): void {
    command.execute();
    this.pushAlreadyExecuted(command);
  }

  /**
   * Records a command that has already been applied (e.g. end of a gizmo drag).
   */
  public pushAlreadyExecuted(command: Command): void {
    this.undoStack.push(command);
    if (this.undoStack.length > MAX_HISTORY) {
      this.undoStack.shift();
    }
    this.redoStack = [];
    this.emitState();
  }

  public undo(): boolean {
    const command = this.undoStack.pop();
    if (!command) return false;
    command.undo();
    this.redoStack.push(command);
    EngineLogger.info('History', `Undo: ${command.label}`);
    this.emitState();
    return true;
  }

  public redo(): boolean {
    const command = this.redoStack.pop();
    if (!command) return false;
    command.execute();
    this.undoStack.push(command);
    EngineLogger.info('History', `Redo: ${command.label}`);
    this.emitState();
    return true;
  }

  public clear(): void {
    this.undoStack = [];
    this.redoStack = [];
    this.emitState();
  }

  public getSnapshot() {
    return {
      canUndo: this.canUndo,
      canRedo: this.canRedo,
      undoLabel: this.undoLabel,
      redoLabel: this.redoLabel,
    };
  }

  private emitState(): void {
    this.emit('change', this.getSnapshot());
  }
}

export class LambdaCommand implements Command {
  public readonly label: string;
  private readonly doFn: () => void;
  private readonly undoFn: () => void;

  constructor(label: string, doFn: () => void, undoFn: () => void) {
    this.label = label;
    this.doFn = doFn;
    this.undoFn = undoFn;
  }

  public execute(): void {
    this.doFn();
  }

  public undo(): void {
    this.undoFn();
  }
}
