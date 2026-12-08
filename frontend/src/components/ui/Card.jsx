export function Card({ children, className = '', ...rest }) {
  return (
    <div className={`card ${className}`.trim()} {...rest}>
      {children}
    </div>
  );
}

export function CardHeader({ children, className = '', ...rest }) {
  return <div className={`card-header ${className}`.trim()} {...rest}>{children}</div>;
}

export function CardTitle({ children, className = '', as: Component = 'h3', ...rest }) {
  return (
    <Component className={`card-title ${className}`.trim()} {...rest}>
      {children}
    </Component>
  );
}

export function CardDescription({ children, className = '', ...rest }) {
  return <p className={`card-description ${className}`.trim()} {...rest}>{children}</p>;
}

export function CardContent({ children, className = '', ...rest }) {
  return <div className={`card-content ${className}`.trim()} {...rest}>{children}</div>;
}

export function CardFooter({ children, className = '', ...rest }) {
  return <div className={`card-footer ${className}`.trim()} {...rest}>{children}</div>;
}
