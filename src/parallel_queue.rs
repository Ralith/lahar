use std::{
    cell::{Cell, RefCell},
    collections::{BinaryHeap, VecDeque},
    mem::ManuallyDrop,
    num::NonZeroU64,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
};

use lye::{Device, TaggedStructure, ext, vk};

pub struct ParallelQueue {
    shared: Arc<Shared>,
    recv: mpsc::Receiver<Message>,
    /// The highest value that will be signaled by work submitted to the queue so far,
    /// or 0 if no work has been submitted
    last_submitted: u64,
    /// The next value that should be submitted to the queue. Usually matches `last_submitted + 1`, but
    /// dropped unsubmitted work will increment `next_to_submit` without incrementing `last_submitted`.
    next_to_submit: u64,
    /// The highest value the semaphore has reached
    last_signaled: u64,
    pending: BinaryHeap<Message>,
    queue: vk::Queue,
    debug: Option<DebugLabelContext>,
}

impl ParallelQueue {
    /// # Safety
    /// - `queue_family_index` must be associated with `queue` under `device`
    /// - `debug_utils` must be associated with `device`
    pub unsafe fn new(
        device: &Device,
        queue_family_index: u32,
        queue: vk::Queue,
        debug_utils: Option<&ext::debug_utils::Device>,
    ) -> Self {
        unsafe {
            let (send, recv) = mpsc::channel();
            let semaphore = device
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push(
                        &mut vk::SemaphoreTypeCreateInfo::default()
                            .semaphore_type(vk::SemaphoreType::TIMELINE),
                    ),
                    None,
                )
                .unwrap();
            let shared = Arc::new(Shared {
                queue_family_index,
                first_unallocated: AtomicU64::new(1),
                semaphore,
                send,
            });
            Self {
                shared,
                recv,
                last_submitted: 0,
                next_to_submit: 1,
                last_signaled: 0,
                pending: BinaryHeap::new(),
                queue,
                debug: debug_utils.map(|x| DebugLabelContext::new(device, x, queue_family_index)),
            }
        }
    }

    /// # Safety
    /// `device` must match that passed to `new` and no work may be in flight, as determined by
    /// calling `drain` after all work has been submitted.
    pub unsafe fn destroy(&mut self, device: &Device) {
        unsafe {
            device.destroy_semaphore(self.shared.semaphore, None);
            self.debug.as_mut().map(|x| x.destroy(device));
        }
    }

    #[inline]
    pub fn semaphore(&self) -> vk::Semaphore {
        self.shared.semaphore
    }

    /// # Safety
    /// `device` must match that passed to `new`
    pub unsafe fn drive(&mut self, device: &Device) {
        unsafe {
            while let Ok(work) = self.recv.try_recv() {
                self.pending.push(work);
            }
            let mut cmds = Vec::new();
            // Queue up the next contiguous run of work. By mandating that work be submitted in order
            // without gaps, we make the semaphore counter value a reliable indicator of when a work
            // item's execution is complete.
            while self
                .pending
                .peek()
                .map_or(false, |work| work.time().get() == self.next_to_submit)
            {
                if let Message::Execute(work) = self.pending.pop().unwrap() {
                    if let Some(debug) = &self.debug
                        && cmds.is_empty()
                    {
                        cmds.push(debug.begin);
                    }
                    cmds.push(work.cmd);
                    self.last_submitted = self.next_to_submit;
                }
                self.next_to_submit += 1;
            }
            if cmds.is_empty() {
                return;
            }
            if let Some(debug) = &self.debug {
                cmds.push(debug.end);
            }
            device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&cmds)
                        .signal_semaphores(&[self.shared.semaphore])
                        .push(
                            &mut vk::TimelineSemaphoreSubmitInfo::default()
                                .signal_semaphore_values(&[self.last_submitted]),
                        )],
                    vk::Fence::null(),
                )
                .unwrap();
        }
    }

    /// Wait until a submission is complete or `wake` reaches `wake_value`, returning the current
    /// timeline value
    ///
    /// Useful for driving the queue on a dedicated background thread.
    ///
    /// # Safety
    ///
    /// `device` must match that passed to `new`, and `wake` must be a valid timeline semaphore from
    /// `device`
    #[inline]
    pub unsafe fn park(&mut self, device: &Device, wake: vk::Semaphore, wake_value: u64) -> u64 {
        unsafe {
            device
                .wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&[self.shared.semaphore, wake])
                        .values(&[self.last_signaled + 1, wake_value])
                        .flags(vk::SemaphoreWaitFlags::ANY),
                    !0,
                )
                .unwrap();
            let complete = device
                .get_semaphore_counter_value(self.shared.semaphore)
                .unwrap();
            self.last_signaled = complete;
            complete
        }
    }

    /// Wait until all work submitted so far is complete
    ///
    /// Does not wait for work that has been allocated but not submitted.
    ///
    /// # Safety
    ///
    /// `device` must match that passed to `new`
    #[inline]
    pub unsafe fn drain(&mut self, device: &Device) {
        unsafe {
            device
                .wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&[self.shared.semaphore])
                        .values(&[self.last_submitted]),
                    !0,
                )
                .unwrap();
            self.last_signaled = self.last_submitted;
        }
    }

    /// # Safety
    /// `device` must match that passed to `new`
    pub unsafe fn handle(&self, device: &Device) -> Handle {
        unsafe { self.shared.handle(device) }
    }
}

struct DebugLabelContext {
    pool: vk::CommandPool,
    begin: vk::CommandBuffer,
    end: vk::CommandBuffer,
}

impl DebugLabelContext {
    unsafe fn new(
        device: &Device,
        debug_utils: &ext::debug_utils::Device,
        queue_family_index: u32,
    ) -> Self {
        unsafe {
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family_index),
                    None,
                )
                .unwrap();
            let cmds = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_buffer_count(2)
                        .command_pool(pool),
                )
                .unwrap();

            let begin = cmds[0];
            device
                .begin_command_buffer(
                    begin,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
                )
                .unwrap();
            debug_utils.cmd_begin_debug_utils_label(
                begin,
                &vk::DebugUtilsLabelEXT::default().label_name(c"async work"),
            );
            device.end_command_buffer(begin).unwrap();

            let end = cmds[1];
            device
                .begin_command_buffer(
                    end,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
                )
                .unwrap();
            debug_utils.cmd_end_debug_utils_label(end);
            device.end_command_buffer(end).unwrap();

            Self { pool, begin, end }
        }
    }

    unsafe fn destroy(&mut self, device: &Device) {
        unsafe {
            device.destroy_command_pool(self.pool, None);
        }
    }
}

struct Shared {
    queue_family_index: u32,
    semaphore: vk::Semaphore,
    /// The lowest value that has not yet been associated with any work
    first_unallocated: AtomicU64,
    /// For cloning by handles.
    send: mpsc::Sender<Message>,
}

impl Shared {
    /// # Safety
    /// `device` must match that passed to [`ParallelQueue::new`]
    unsafe fn handle(self: &Arc<Self>, device: &Device) -> Handle {
        unsafe {
            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(self.queue_family_index)
                        .flags(
                            vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                                | vk::CommandPoolCreateFlags::TRANSIENT,
                        ),
                    None,
                )
                .unwrap();
            let spare_cmds = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .command_buffer_count(32),
                )
                .unwrap();
            Handle {
                shared: self.clone(),
                cmd_pool,
                spare_cmds: RefCell::new(spare_cmds),
                in_flight: RefCell::default(),
                highest_sent_for_submission: Cell::new(0),
            }
        }
    }
}

/// Context for recording commands for asynchronous execution
///
/// To ensure host synchronization of the command pool underlying `cmd`, commands must not be
/// recorded to `cmd` outside the lifetime `'a`.
pub struct Work<'a> {
    inner: ErasedWork,
    // `cmd` is morally a pointer into `cmd_pool` in `Handle`, so this is needed for soundness as
    // well as convenience.
    handle: &'a Handle,
    device: &'a Device,
}

impl Work<'_> {
    /// Command buffer to record commands onto
    pub fn cmd(&self) -> vk::CommandBuffer {
        self.inner.cmd
    }

    /// Value the timeline semaphore will reach when `cmd` has been executed
    pub fn time(&self) -> NonZeroU64 {
        self.inner.time
    }

    /// Send recorded commands out for execution
    pub fn end(self) {
        let this = ManuallyDrop::new(self);
        // Safety:
        // - `device` is the same one passed to `begin`
        // - Our lifetime guarantees synchronized access to the command pool behind `cmd`
        unsafe {
            this.device.end_command_buffer(this.inner.cmd).unwrap();
            this.handle
                .highest_sent_for_submission
                .update(|value| this.inner.time.get().max(value));
            this.handle
                .shared
                .send
                .send(Message::Execute(this.inner))
                .unwrap();
        }
    }
}

impl Drop for Work<'_> {
    fn drop(&mut self) {
        // Safety:
        // - `device` is the same one passed to `begin`
        // - Our lifetime guarantees synchronized access to the command pool behind `cmd`
        unsafe {
            self.device
                .reset_command_buffer(self.inner.cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            self.handle
                .shared
                .send
                .send(Message::Reset(self.inner.time))
                .unwrap();
        }
    }
}

#[derive(Copy, Clone)]
struct ErasedWork {
    cmd: vk::CommandBuffer,
    time: NonZeroU64,
}

pub struct Handle {
    shared: Arc<Shared>,
    cmd_pool: vk::CommandPool,
    spare_cmds: RefCell<Vec<vk::CommandBuffer>>,
    in_flight: RefCell<VecDeque<ErasedWork>>,
    highest_sent_for_submission: Cell<u64>,
}

impl Handle {
    /// # Safety
    /// `device` must match that passed to [`ParallelQueue::new`] and no work may be in flight
    pub unsafe fn destroy(&mut self, device: &Device) {
        unsafe {
            device.destroy_command_pool(self.cmd_pool, None);
        }
    }

    #[inline]
    pub fn semaphore(&self) -> vk::Semaphore {
        self.shared.semaphore
    }

    #[inline]
    pub fn cmd_pool(&self) -> vk::CommandPool {
        self.cmd_pool
    }

    /// Obtain a command buffer that commands may be recorded into
    ///
    /// The [`Work`] must be dropped or [`end`](Work::end)ed soon to avoid stalling the queue.
    ///
    /// # Safety
    /// - `device` must match that passed to [`ParallelQueue::new`]
    /// - [`Work::cmd`] must not be used outside the lifetime of the returned [`Work`]
    pub unsafe fn begin<'a>(&'a self, device: &'a Device) -> Work<'a> {
        let mut spare_cmds = self.spare_cmds.borrow_mut();
        let mut in_flight = self.in_flight.borrow_mut();
        unsafe {
            let time = NonZeroU64::new_unchecked(
                self.shared
                    .first_unallocated
                    .fetch_add(1, Ordering::Relaxed),
            );
            let cmd = match spare_cmds.pop() {
                Some(cmd) => cmd,
                None => {
                    let complete = device
                        .get_semaphore_counter_value(self.shared.semaphore)
                        .unwrap();
                    while in_flight
                        .front()
                        .map_or(false, |work| work.time.get() <= complete)
                    {
                        spare_cmds.push(in_flight.pop_front().unwrap().cmd);
                    }
                    if spare_cmds.is_empty() {
                        spare_cmds.extend(
                            device
                                .allocate_command_buffers(
                                    &vk::CommandBufferAllocateInfo::default()
                                        .command_pool(self.cmd_pool)
                                        .command_buffer_count(32),
                                )
                                .unwrap(),
                        );
                    }
                    spare_cmds.pop().unwrap()
                }
            };
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            let work = ErasedWork { cmd, time };
            in_flight.push_back(work);
            Work {
                inner: work,
                handle: self,
                device,
            }
        }
    }

    /// Create another handle to the same underlying [`ParallelQueue`]
    ///
    /// # Safety
    /// `device` must match that passed to `new`
    pub unsafe fn handle(&self, device: &Device) -> Handle {
        unsafe { self.shared.handle(device) }
    }

    /// Wait until all work sent for submission via this [`Handle`] so far is complete
    ///
    /// Does not wait for work that has been allocated but not sent for submission. However, it will
    /// wait for work sent for submission but not yet submitted.
    ///
    /// Work sent for submission is only actually submitted when [`ParallelQueue::drive`] is called,
    /// so to avoid deadlock, do not call this function if the parallel queue is no longer being driven,
    /// and new work may have been sent for submission via this [`Handle`] since then.
    ///
    /// # Safety
    /// `device` must match that passed to `new`
    pub unsafe fn drain(&self, device: &Device) {
        unsafe {
            device
                .wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&[self.shared.semaphore])
                        .values(&[self.highest_sent_for_submission.get()]),
                    !0,
                )
                .unwrap();
        }
    }
}

enum Message {
    Execute(ErasedWork),
    Reset(NonZeroU64),
}

impl Message {
    fn time(&self) -> NonZeroU64 {
        match *self {
            Message::Execute(ref work) => work.time,
            Message::Reset(time) => time,
        }
    }
}

impl Eq for Message {}

impl PartialEq for Message {
    fn eq(&self, other: &Self) -> bool {
        self.time() == other.time()
    }
}

impl Ord for Message {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.time().cmp(&other.time()).reverse()
    }
}

impl PartialOrd for Message {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
