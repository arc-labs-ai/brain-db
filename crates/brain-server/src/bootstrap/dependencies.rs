//! Activation of the mandatory classifier and embedder before serving.

use std::future::Future;

use tokio::runtime::Handle;
use tokio::task::{JoinError, JoinHandle};

use crate::connection::ShutdownSignal;

#[derive(Debug, Clone, Copy)]
pub enum Dependency {
    Embedder,
    Classifier,
}

impl Dependency {
    pub fn task_failure(self) -> &'static str {
        match self {
            Self::Embedder => "embedder load task failed",
            Self::Classifier => "classifier load task failed",
        }
    }

    fn report(self, state: &'static str) {
        let dependency = match self {
            Self::Embedder => "embedder",
            Self::Classifier => "classifier",
        };
        tracing::debug!(dependency, state, "startup dependency");
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DependencyError<EmbedderError, ClassifierError> {
    #[error("embedder initialization failed: {0}")]
    Embedder(#[source] EmbedderError),
    #[error("classifier initialization failed: {0}")]
    Classifier(#[source] ClassifierError),
    #[error("{dependency:?} load task failed: {source}")]
    Task {
        dependency: Dependency,
        #[source]
        source: JoinError,
    },
}

/// The outcome of supervising the mandatory boot tasks.
pub enum DependencyActivation<Embedder, Classifier, EmbedderError, ClassifierError> {
    Ready {
        embedder: Embedder,
        classifier: Classifier,
    },
    Failed(DependencyError<EmbedderError, ClassifierError>),
    Cancelled,
}

/// Owns exactly one attempt to load each required dependency.
pub struct PendingDependencies<Embedder, Classifier, EmbedderError, ClassifierError> {
    embedder: PendingDependency<Embedder, EmbedderError>,
    classifier: PendingDependency<Classifier, ClassifierError>,
}

impl<Embedder, Classifier, EmbedderError, ClassifierError>
    PendingDependencies<Embedder, Classifier, EmbedderError, ClassifierError>
where
    Embedder: Send + 'static,
    Classifier: Send + 'static,
    EmbedderError: Send + 'static,
    ClassifierError: Send + 'static,
{
    pub fn start(
        runtime: &Handle,
        embedder: impl Future<Output = Result<Embedder, EmbedderError>> + Send + 'static,
        classifier: impl FnOnce() -> Result<Classifier, ClassifierError> + Send + 'static,
    ) -> Self {
        Dependency::Classifier.report("loading");
        let classifier = runtime.spawn_blocking(classifier);
        Dependency::Embedder.report("loading");
        let embedder = runtime.spawn(embedder);
        Self {
            embedder: PendingDependency::new(Dependency::Embedder, embedder),
            classifier: PendingDependency::new(Dependency::Classifier, classifier),
        }
    }

    pub async fn resolve(
        mut self,
        mut shutdown: ShutdownSignal,
    ) -> DependencyActivation<Embedder, Classifier, EmbedderError, ClassifierError> {
        let embedder = self.embedder.finish(DependencyError::Embedder);
        let classifier = self.classifier.finish(DependencyError::Classifier);
        let result = tokio::select! {
            biased;
            () = shutdown.recv() => return DependencyActivation::Cancelled,
            result = async { tokio::try_join!(embedder, classifier) } => result,
        };
        if shutdown.is_signalled() {
            return DependencyActivation::Cancelled;
        }
        match result {
            Ok((embedder, classifier)) => DependencyActivation::Ready {
                embedder,
                classifier,
            },
            Err(error) => DependencyActivation::Failed(error),
        }
    }
}

struct PendingDependency<Value, Error> {
    dependency: Dependency,
    task: Option<JoinHandle<Result<Value, Error>>>,
}

impl<Value, Error> PendingDependency<Value, Error> {
    fn new(dependency: Dependency, task: JoinHandle<Result<Value, Error>>) -> Self {
        Self {
            dependency,
            task: Some(task),
        }
    }

    async fn finish<EmbedderError, ClassifierError>(
        &mut self,
        reject: impl FnOnce(Error) -> DependencyError<EmbedderError, ClassifierError>,
    ) -> Result<Value, DependencyError<EmbedderError, ClassifierError>> {
        let result = self.task.as_mut().expect("one pending boot task").await;
        self.task = None;
        match result {
            Ok(Ok(value)) => {
                self.dependency.report("ready");
                Ok(value)
            }
            Ok(Err(error)) => {
                self.dependency.report("failed");
                Err(reject(error))
            }
            Err(source) => {
                self.dependency.report("failed");
                Err(DependencyError::Task {
                    dependency: self.dependency,
                    source,
                })
            }
        }
    }
}

impl<Value, Error> Drop for PendingDependency<Value, Error> {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            self.dependency.report("cancelled");
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::future::ready;
    use std::io;
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::time::Duration;

    use brain_extractors::ExtractorError;
    use tokio::sync::oneshot;
    use tokio::time::timeout;

    use super::*;
    use crate::linux_main::ClassifierLoadError;

    const TEST_TIMEOUT: Duration = Duration::from_secs(2);

    async fn suspended_embedder(
        started: oneshot::Sender<()>,
        alive: oneshot::Sender<()>,
    ) -> Result<(), io::Error> {
        let _alive = alive;
        started.send(()).unwrap();
        std::future::pending().await
    }

    #[tokio::test]
    async fn startup_dependency_activation_returns_both_loaded_values() {
        let (_trigger, signal) = ShutdownSignal::channel();
        let (embedder, classifier) = (Box::new(11), Box::new(23));
        let address = (&*embedder as *const i32, &*classifier as *const i32);
        let pending = PendingDependencies::start(
            &Handle::current(),
            ready(Ok::<_, io::Error>(embedder)),
            move || Ok::<_, ClassifierLoadError>(classifier),
        );
        let result = timeout(TEST_TIMEOUT, pending.resolve(signal))
            .await
            .unwrap();
        let DependencyActivation::Ready {
            embedder,
            classifier,
        } = result
        else {
            panic!("both dependencies are ready");
        };
        assert_eq!(
            (&*embedder as *const i32, &*classifier as *const i32),
            address
        );
        assert_eq!((*embedder, *classifier), (11, 23));
    }

    #[tokio::test]
    async fn startup_dependency_activation_reports_classifier_rejection_and_aborts_embedder() {
        let (_trigger, signal) = ShutdownSignal::channel();
        let (started, observed_start) = oneshot::channel();
        let (alive, embedder_exit) = oneshot::channel();
        let path = PathBuf::from("/models/classifier");
        let source = ExtractorError::ModelIdentityMismatch {
            path: path.clone(),
            expected: "bundled-fingerprint",
            actual: "changed-fingerprint".to_owned(),
        };
        let reported = source.clone();
        let pending = PendingDependencies::start(
            &Handle::current(),
            suspended_embedder(started, alive),
            move || Err::<(), _>(ClassifierLoadError::Load { path, source }),
        );
        timeout(TEST_TIMEOUT, observed_start)
            .await
            .unwrap()
            .unwrap();
        let result = timeout(TEST_TIMEOUT, pending.resolve(signal))
            .await
            .unwrap();
        let DependencyActivation::Failed(error @ DependencyError::Classifier(_)) = result else {
            panic!("the classifier failure must stop activation");
        };
        assert_eq!(
            error
                .source()
                .and_then(|error| error.source())
                .and_then(|source| source.downcast_ref::<ExtractorError>()),
            Some(&reported),
        );
        assert!(timeout(TEST_TIMEOUT, embedder_exit).await.unwrap().is_err());
    }

    #[test]
    fn missing_classifier_reports_location_and_install_command() {
        let error = ClassifierLoadError::Undiscovered {
            expected: "/models/classifier".to_owned(),
        }
        .to_string();
        assert!(error.contains("classifier (NER) model not found at /models/classifier"));
        assert!(error.contains(".devcontainer/bootstrap-model.sh --only ner"));
    }

    #[tokio::test]
    async fn startup_dependency_activation_reports_embedder_failure_while_classifier_is_running() {
        let (_trigger, signal) = ShutdownSignal::channel();
        let (started, observed_start) = oneshot::channel();
        let (release, wait_for_release) = mpsc::channel::<()>();
        let (finished, observed_finish) = oneshot::channel();
        let pending = PendingDependencies::start(
            &Handle::current(),
            ready(Err::<(), _>(io::Error::other("provider refused startup"))),
            move || {
                started.send(()).unwrap();
                let _ = wait_for_release.recv();
                finished.send(()).unwrap();
                Ok::<_, ClassifierLoadError>(())
            },
        );
        timeout(TEST_TIMEOUT, observed_start)
            .await
            .unwrap()
            .unwrap();
        let result = timeout(TEST_TIMEOUT, pending.resolve(signal))
            .await
            .unwrap();
        assert!(matches!(
            result,
            DependencyActivation::Failed(DependencyError::Embedder(error))
                if error.to_string() == "provider refused startup"
        ));
        drop(release);
        timeout(TEST_TIMEOUT, observed_finish)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn startup_dependency_activation_cancels_on_shutdown_while_loading() {
        let (trigger, signal) = ShutdownSignal::channel();
        let (started, observed_start) = oneshot::channel();
        let (alive, embedder_exit) = oneshot::channel();
        let pending = PendingDependencies::start(
            &Handle::current(),
            suspended_embedder(started, alive),
            || Ok::<_, ClassifierLoadError>(()),
        );
        timeout(TEST_TIMEOUT, observed_start)
            .await
            .unwrap()
            .unwrap();
        trigger.signal();
        let result = timeout(TEST_TIMEOUT, pending.resolve(signal))
            .await
            .unwrap();
        assert!(matches!(result, DependencyActivation::Cancelled));
        assert!(timeout(TEST_TIMEOUT, embedder_exit).await.unwrap().is_err());
    }
}
