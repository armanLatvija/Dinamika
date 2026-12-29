import { EventEmitter } from './EventEmitter';

export type LogLevel = 'info' | 'warn' | 'error';

export interface LogEntry {
  id: number;
  timestamp: string;
  level: LogLevel;
  category: string;
  message: string;
}

interface LoggerEvents {
  log: LogEntry;
  clear: void;
  [key: string]: unknown;
}

const MAX_LOG_ENTRIES = 300;

class EngineLoggerImpl extends EventEmitter<LoggerEvents> {
  private entries: LogEntry[] = [];
  private nextId = 1;

  public getEntries(): readonly LogEntry[] {
    return this.entries;
  }

  public info(category: string, message: string): void {
    this.push('info', category, message);
    console.info(`[Dinamika/${category}] ${message}`);
  }

  public warn(category: string, message: string): void {
    this.push('warn', category, message);
    console.warn(`[Dinamika/${category}] ${message}`);
  }

  public error(category: string, message: string, error?: unknown): void {
    const detail =
      error instanceof Error
        ? `${message}: ${error.message}`
        : error !== undefined
          ? `${message}: ${String(error)}`
          : message;
    this.push('error', category, detail);
    console.error(`[Dinamika/${category}] ${detail}`, error ?? '');
  }

  public clear(): void {
    this.entries = [];
    this.emit('clear', undefined);
  }

  private push(level: LogLevel, category: string, message: string): void {
    const now = new Date();
    const timestamp = now.toTimeString().slice(0, 8) + '.' + String(now.getMilliseconds()).padStart(3, '0');
    const entry: LogEntry = {
      id: this.nextId++,
      timestamp,
      level,
      category,
      message,
    };
    this.entries.push(entry);
    if (this.entries.length > MAX_LOG_ENTRIES) {
      this.entries.splice(0, this.entries.length - MAX_LOG_ENTRIES);
    }
    this.emit('log', entry);
  }
}

export const EngineLogger = new EngineLoggerImpl();
