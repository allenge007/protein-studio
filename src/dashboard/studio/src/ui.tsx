import {
  type ReactNode,
  type ComponentProps,
  createContext,
  useContext,
  useState,
} from "react";
import { Search, ChevronDown, ChevronRight, X, Inbox, LoaderCircle, Shield, Radio, BookOpen } from "lucide-react";
import { Button as BaseButton } from "@/components/motion/button";
import { Input as BeInput, type InputProps } from "@/components/motion/input";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import {
  Combobox,
  ComboboxTrigger,
  ComboboxInput,
  ComboboxContent,
  ComboboxList,
  ComboboxItem,
  ComboboxEmpty,
} from "@/components/motion/combobox";
import {
  Collapsible,
  CollapsibleTrigger,
  CollapsibleContent,
} from "@/components/motion/collapsible";
import { MorphingModal } from "@/components/motion/morphing-modal";
import {
  AnimatedToastStack,
  useAnimatedToastStack,
} from "@/components/motion/animated-toast-stack";
import { Card } from "@/components/motion/card";
import {
  AnimatedBadge,
  type AnimatedBadgeStatus,
} from "@/components/motion/animated-badge";
import { Loader } from "@/components/motion/loader";
import { Tooltip } from "@/components/motion/tooltip";
import { statusText, tone } from "./domain";
export function Input({ classNames, ...props }: InputProps) {
  return (
    <BeInput
      {...props}
      classNames={{
        ...classNames,
        field: "studio-input-field " + (classNames?.field || ""),
      }}
    />
  );
}
export function Button({
  className,
  ...props
}: ComponentProps<typeof BaseButton>) {
  return (
    <BaseButton {...props} className={"studio-button " + (className || "")} />
  );
}
export function IconButton({
  label,
  children,
  onClick,
  disabled = false,
}: {
  label: string;
  children: ReactNode;
  onClick: () => void;
  disabled?: boolean;
}) {
  return (
    <Tooltip content={label}>
      <Button
        variant="ghost"
        size="icon"
        aria-label={label}
        title={label}
        onClick={onClick}
        disabled={disabled}
        className="icon-button"
      >
        {children}
      </Button>
    </Tooltip>
  );
}
export function Tag({
  status,
  children,
  color,
  icon,
  showIcon,
}: {
  status?: string;
  children?: ReactNode;
  color?: string;
  icon?: ReactNode;
  showIcon?: boolean;
}) {
  const c = color || tone(status);
  const badge: Record<string, AnimatedBadgeStatus> = {
    blue: "info",
    green: "success",
    amber: "warning",
    red: "danger",
  };
  const resolvedIcon =
    icon !== undefined
      ? icon
      : status === "guard" || status === "block"
        ? <Shield size={12} />
        : status === "sensor"
          ? <Radio size={12} />
          : status === "plain"
            ? <BookOpen size={12} />
            : undefined;
  return (
    <AnimatedBadge
      size="sm"
      status={badge[c] || "neutral"}
      icon={resolvedIcon}
      showIcon={showIcon}
      pulse={false}
      className={"tag " + c}
    >
      {children || statusText(status)}
    </AnimatedBadge>
  );
}
export function Panel({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Card className={"panel " + className}>
      {title && (
        <div className="panel-heading">
          <div>
            <h3>{title}</h3>
            {subtitle && <p>{subtitle}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </Card>
  );
}
export function Empty({
  children,
  loading = false,
}: {
  children: ReactNode;
  loading?: boolean;
}) {
  return (
    <div className={"empty " + (loading ? "loading" : "")}>
      {loading ? <Loader size={24} label="正在读取" /> : <Inbox size={25} />}
      <span>{children}</span>
    </div>
  );
}
export function SearchField({
  value,
  onChange,
  placeholder = "搜索",
}: {
  value: string;
  onChange: (s: string) => void;
  placeholder?: string;
}) {
  return (
    <Input
      aria-label={placeholder}
      value={value}
      onChange={onChange}
      placeholder={placeholder}
      leftIcon={<Search size={15} />}
      classNames={{ root: "search-field", input: "text-sm" }}
    />
  );
}
export function Choice({
  value,
  onChange,
  options,
  label = "选择",
}: {
  value: string;
  onChange: (s: string) => void;
  options: { value: string; label: string; icon?: ReactNode }[];
  label?: string;
}) {
  return (
    <Combobox value={value} onValueChange={onChange}>
      <ComboboxTrigger className="choice">
        <ComboboxInput
          aria-label={label}
          placeholder={options.find((o) => o.value === value)?.label || label}
        />
      </ComboboxTrigger>
      <ComboboxContent className="choice-popover">
        <ComboboxList>
          <ComboboxEmpty>没有匹配结果</ComboboxEmpty>
          {options.map((o) => (
            <ComboboxItem
              key={o.value}
              value={o.value}
              textValue={o.label}
              keywords={[o.label]}
            >
              {o.icon}
              <span>{o.label}</span>
            </ComboboxItem>
          ))}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  );
}
export function Segments({
  value,
  onChange,
  items,
  className,
  listClassName,
  ariaLabel,
}: {
  value: string;
  onChange: (s: string) => void;
  items: [string, ReactNode][];
  className?: string;
  listClassName?: string;
  ariaLabel?: string;
}) {
  return (
    <Tabs value={value} onValueChange={onChange} className={className}>
      <TabsList
        className={"segment-list " + (listClassName || "")}
        aria-label={ariaLabel}
      >
        {items.map(([v, l]) => (
          <TabsTrigger value={v} key={v}>
            {l}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  );
}
export function Disclosure({
  title,
  children,
  defaultOpen = false,
  variant = "card",
  className = "",
}: {
  title: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  variant?: "card" | "flat";
  className?: string;
}) {
  return (
    <Collapsible
      defaultOpen={defaultOpen}
      className={
        "disclosure" +
        (variant === "flat" ? " disclosure-flat" : "") +
        (className ? " " + className : "")
      }
    >
      <CollapsibleTrigger className="disclosure-heading">
        <span className="disclosure-title">{title}</span>
        <ChevronDown
          size={14}
          className="disclosure-chevron"
          aria-hidden="true"
        />
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="disclosure-content">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}
export function Modal({
  open,
  onClose,
  title,
  children,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
}) {
  return (
    <MorphingModal
      viewId={open ? "studio-modal" : null}
      onClose={onClose}
      placement="center"
      ariaLabel={title}
      className="studio-modal-shell"
    >
      <div className="studio-modal">
        <div className="panel-heading">
          <h2>{title}</h2>
          <IconButton label="关闭" onClick={onClose}>
            <X size={18} />
          </IconButton>
        </div>
        {children}
      </div>
    </MorphingModal>
  );
}
export function ConfirmModal({
  open,
  title,
  message,
  detail,
  confirmLabel = "确认执行",
  cancelLabel = "取消",
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: ReactNode;
  detail?: ReactNode;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <Modal open={open} onClose={onCancel} title={title}>
      <div className="studio-confirm-body">
        <p className="studio-confirm-msg">{message}</p>
        {detail && <div className="studio-confirm-detail">{detail}</div>}
        <div className="studio-confirm-actions">
          <Button variant="outline" size="sm" disabled={busy} onClick={onCancel}>
            {cancelLabel}
          </Button>
          <Button
            variant="primary"
            className={danger ? "fw-btn-danger" : ""}
            size="sm"
            disabled={busy}
            onClick={onConfirm}
          >
            {confirmLabel}
          </Button>
        </div>
      </div>
    </Modal>
  );
}

const ToastContext = createContext<(message: string, error?: boolean) => void>(
  () => {},
);
export const useToast = () => useContext(ToastContext);
export function ToastProvider({ children }: { children: ReactNode }) {
  const { toasts, showToast, dismissToast } = useAnimatedToastStack();
  return (
    <ToastContext.Provider
      value={(title, error = false) =>
        showToast({
          title,
          status: error ? "error" : "success",
          duration: error ? 0 : 3000,
        })
      }
    >
      {children}
      <AnimatedToastStack toasts={toasts} onDismiss={dismissToast} />
    </ToastContext.Provider>
  );
}
export function Stat({
  label,
  value,
  unit,
  note,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  note?: string;
}) {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>
        {value}
        <small>{unit}</small>
      </strong>
      {note && <p>{note}</p>}
    </div>
  );
}
export function Meter({
  value,
  max,
  label,
}: {
  value: number;
  max: number;
  label?: string;
}) {
  return (
    <div className="meter-wrap">
      {label && <span>{label}</span>}
      <div
        className="meter"
        role="meter"
        aria-label={label || "占用"}
        aria-valuemin={0}
        aria-valuemax={Math.max(1, max)}
        aria-valuenow={value}
      >
        <i
          style={{
            width: Math.min(100, max > 0 ? (value / max) * 100 : 0) + "%",
          }}
        />
      </div>
      <small>
        {value} / {max}
      </small>
    </div>
  );
}
